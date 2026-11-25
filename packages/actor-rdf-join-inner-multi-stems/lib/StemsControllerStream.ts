import { ActionContextKey } from '@comunica/core';
import type {
  IAdaptivePlanStatistics,
  IPlanStatistic,
  IPlanSummary,
  IProducedTupleSummary,
  IStatsOperators,
  Logger,
} from '@comunica/types';
import { Bindings } from '@comunica/utils-bindings-factory';
import { AsyncIterator } from 'asynciterator';
import type { StemsOperatorStream, ISelectivityData } from './StemsOperatorStream';
import type { IRouteTableOperation, IStemsRouter, IStemsRoutingEntry } from './routers/BaseRouter';
import { bitForIndex, getSetBitIndexes, isDisjointMask, mergeMasks } from './utils/BitUtils';
import type * as RDF from '@rdfjs/types';
import type { IBoundValues } from './filters/DelegatedPatternsFilter';
import { boundValueKey, DelegatedPatternsFilter } from './filters/DelegatedPatternsFilter';
import { DelegatedPatternsFilterIndex } from './filters/DelegatedPatternsFilterIndex';
import { CompositeClaim } from './filters/CompositeClaim';
import { KeysMergeBindingsContext } from '@comunica/context-entries';
import type { StemsTimeseries, IStemsJoinState } from './StemsTimeseries';

export class StemsControllerStream extends AsyncIterator<Bindings> {
  /**
   * Whether composite resources are attached to the base operators they cover as further indexes
   * ('virtual sources'), instead of being operators of their own that the router offers as alternative
   * routes. Attached, a probe looks a composite resource up when it visits one of the operators the
   * resource covers, so no copy of it is routed to the resource and no route has to be split for it.
   */
  public static VIRTUAL_COMPOSITES = true;
  /**
   * Whether a split over a composite resource's block drops the copies its claim shows cannot produce
   * anything (claim-directed routing, see claimDirectedSteps). Only applies to composite resources that
   * are operators of their own, so not with VIRTUAL_COMPOSITES.
   */
  public static CLAIM_DIRECTED_ROUTING = true;
  /**
   * Whether a pass reads a composite resource operator until it has nothing ready, rather than one item
   * like a base operator. On unless STEMS_DRAIN_COMPOSITES=0 (to measure what draining costs the base
   * operators).
   */
  public static DRAIN_COMPOSITES = process.env.STEMS_DRAIN_COMPOSITES !== '0';
  /**
   * Claim-directed routing: copies not made because the composite resource cannot join the tuple, copies
   * not made because the base route cannot complete its block, and tuples dropped for the latter reason
   * after declining the composite resource earlier.
   */
  public nClaimSkippedComposite = 0;
  public nClaimSkippedBase = 0;
  public nClaimDroppedDeclined = 0;
  /**
   * The iterators performing the half-joins and producing triple pattern
   * matches
   */
  private readonly stemsIterators: StemsOperatorStream[];
  /**
   * The routing object constructing the routing table.
   */
  private readonly router: IStemsRouter;
  /**
   * Table indicating the next eddieIterator for a given 'done'
   * signature
   */
  private routingTable: Record<string, IStemsRoutingEntry[][]>;
  /**
   * All filters that filter out intermediate results based on
   * if their anchor variables are all filled
   */
  private readonly delegatedPatternsFilters = new DelegatedPatternsFilterIndex();
  /**
   * Flag indicating if the all triple patterns have no new matches.
   * If this flag is set, the iterator should finish all current intermediate
   * results and end.
   */
  private endTuples: boolean;
  /**
   * Loggers for debugging
   */
  private readonly logger: Logger | undefined;
  private readonly logContext: Record<string, any> | undefined;
  private loggedEndEvent = false;
  /**
   * Whether read() is running, during which an item read from an operator can be on its way to the next
   */
  private inRead = false;
  /**
   * Records how the join routes its tuples, at every routing table update
   */
  private readonly timeseries: StemsTimeseries | undefined;
  /**
   * Time spent updating the routing table over the whole execution (ms)
   */
  private timeUpdatingRouting = 0;
  /**
   * The results the join has produced
   */
  private resultsTotal = 0;
  /**
   * Array indicating if operator stream at index i has finished
   * reading the data from its corresponding join entry
   */
  private finishedReading: number[];
  /**
   * The number of processed bindings since the last update
   */
  private bindingsSinceUpdate = 0;
  /**
   * Total bindings processed;
   */
  private bindingsTotal = 0;
  /**
   * How often the routing table should be updated.
   */
  private readonly routingUpdateFrequency: number;


  protected totalProduced: number = 0;

  public constructor(
    eddieIterators: StemsOperatorStream[],
    router: IStemsRouter,
    updateFrequency: number,
    timeseries?: StemsTimeseries,
    logger?: Logger,
    logContext?: Record<string, any>,
  ) {
    super();
    this.stemsIterators = eddieIterators;
    this.finishedReading = Array.from<number>({ length: eddieIterators.length }).fill(0);
    this.router = router;
    this.routingUpdateFrequency = updateFrequency;
    this.routingTable = this.router.createRouteTable(
      this.stemsIterators.map(it => ({
        operations: it.operations,
        doneBitMask: it.doneBitMask,
        variables: it.variables,
        namedNodes: it.namedNodes,
      })),
    );

    this.endTuples = false;

    this.logger = logger;
    this.logContext = logContext;
    this.timeseries = timeseries;
    for (const operator of this.stemsIterators) {
      this.timeseries?.addOperator(operator, false);
    }

    if (this.stemsIterators.some(it => it.readable)) {
      this.readable = true;
    }

    for (const [ index, it ] of this.stemsIterators.entries()) {
      this.listenTo(it, index);
    }
    this.on('end', () => this._end());
  }

  /**
   * Follows the operator at the given index: reads it when it becomes readable, notes when its source
   * has finished, and fails the join when it fails, as the join cannot be complete without it. An
   * operator's error would otherwise be emitted with nobody listening, and so be thrown.
   */
  private listenTo(operator: StemsOperatorStream, index: number): void {
    operator.on('readable', () => this.readable = true);
    operator.on('endRead', () => this.onFinishedReading(index));
    operator.on('error', (error: Error) => this.destroy(error));
  }

  /**
   * Called once the source of the operator at the given index has ended. Once every source has, only
   * the intermediate results still held by the operators are left to process. If none holds any, the
   * join ends right away, without waiting for a consumer to read. Otherwise read() processes them, and
   * the join ends after a pass over the operators that produces nothing.
   *
   * Whether an operator holds work is decided from its buffer and pending matches, not from its readable
   * flag: the flag does not tell whether intermediate results are still being routed between operators,
   * and ending on it can drop them.
   */
  private onFinishedReading(index: number): void {
    this.finishedReading[index] = 1;
    if (this.finishedReading.every(val => val === 1)) {
      this.endTuples = true;
      // Within read(), an item it just read may not have reached any operator yet, and read() ends the
      // join itself once a pass produces nothing
      if (this.inRead || this.stemsIterators.some(operator => operator.hasPendingWork())) {
        this.readable = true;
      } else {
        this._end();
      }
    }
  }

  get numOperators(){
    return this.stemsIterators.length;
  }

  public addOperator(
    stemsOperatorStream: StemsOperatorStream,
    metadata?: Record<string, any>,
  ) {
    this.addDelegatedBlock(stemsOperatorStream, metadata);

    // Composite resources record operators it covers to deduplicate results when the
    // non-composite operators already produced a result that's also in the composite operator
    stemsOperatorStream.coveredOperators = getSetBitIndexes(stemsOperatorStream.doneBitMask)
      .map(index => this.stemsIterators[index]);

    const opIndex = this.stemsIterators.length;
    this.stemsIterators.push(stemsOperatorStream);
    this.finishedReading.push(0);
    for (const attach of this.baseTupleListeners) {
      attach(stemsOperatorStream);
    }
    this.timeseries?.addOperator(stemsOperatorStream, true);

    // Ensure that if the other streams are ended and we get a new stream the controller
    // stream stays open
    this.endTuples = false;
    if (stemsOperatorStream.readable){
      this.readable = true;
    }
    this.listenTo(stemsOperatorStream, opIndex);

    if (StemsControllerStream.VIRTUAL_COMPOSITES && stemsOperatorStream.isCompositeResource) {
      // A virtual source: the base operators it covers look it up when probed, so it gets no routes of its
      // own. Its own tuples are still read here and routed on like any tuple that has joined its entries
      for (const covered of stemsOperatorStream.coveredOperators!) {
        covered.attachedComposites.push(stemsOperatorStream);
      }
      return;
    }

    const updatedTable = this.router.addOperator(
      this.routingTable,
      stemsOperatorStream,
      metadata,
    );

    if (updatedTable) {
      this.routingTable = updatedTable;
    }
  }

  /**
   * Hands the part of the block that a composite resource answers to that resource: the operators
   * it replaces drop their mappings within its authoritative domain. An operator can be fed by the
   * composite resources of several domains (one per pod answering the same operations), so this is
   * done for every resource added to it, not only for the one it was created for.
   */
  public addDelegatedBlock(
    stemsOperatorStream: StemsOperatorStream,
    metadata?: Record<string, any>,
  ): void {
    // Add filters to the operators replaced by this composite resource that filter bindings
    // emitted by the composite resource. This requires the covered operators and domain of the resource
    if (metadata && metadata.anchorTerms && metadata.authoritativeDomain) {
      this.timeseries?.addComposite(stemsOperatorStream.operatorIndex, metadata.authoritativeDomain);
      const anchors: RDF.Term[] = metadata.anchorTerms;

      if (anchors.length === 0) {
        throw new Error(
          `Delegated block for '${metadata.authoritativeDomain}' declares no anchors`,
        );
      }

      // Only the variable anchors are tested per binding, as the constants are settled
      // once below. The coverage check further down needs these as well: a constant anchor
      // never occurs among an operator's variables, so including it there would make every
      // operator look as though it fails to cover the block.
      const anchorVariables = anchors.filter(anchor => anchor.termType === 'Variable');

      // Mapping of operation index to operator index that represents it.
      // so operationToOperatorIndex[0] = 2, means operations[0] = operators[2]
      const operationToOperatorIndex: number[] = metadata.operationToOperatorIndex ?? [];
      // A bound request answers the block only for the values of one variable it was sent with
      const boundVariable: RDF.Variable | undefined = metadata.boundVariable;
      const bound: IBoundValues | undefined = boundVariable === undefined ? undefined : {
        variable: boundVariable.value,
        values: new Set((<RDF.Term[]> metadata.boundValues ?? []).map(boundValueKey)),
      };
      // The variables a base operator has to bind to decide on a mapping when storing it
      const decidingVariables: RDF.Term[] = boundVariable === undefined ?
        anchorVariables :
        [ ...anchorVariables, boundVariable ];
      const delegatedPatternsFilter = new DelegatedPatternsFilter(
          stemsOperatorStream.doneBitMask,
          stemsOperatorStream.operatorIndex,
          anchorVariables.map(anchor => anchor.value),
          (binding: Bindings) => { 
            const sources = binding.getContextEntry(KeysMergeBindingsContext.sourcesBinding);
            if (sources === undefined || sources.length === 0){
              throw new Error(`No valid source in binding for derived resource`);
            }
            return sources;
          },
          metadata.authoritativeDomain,
          stemsOperatorStream.takeTimestamp(),
          bound,
      );
      
      // Constant anchors are decided once, here. In scope they are discharged and never
      // tested per binding again; out of scope the resource cannot answer this block at
      // all, so no filter is registered anywhere and the default operators keep every
      // mapping they produce for it.
      const constantAnchorsInScope = anchors.every(anchor =>
        anchor.termType === 'Variable' ||
        (anchor.termType === 'NamedNode' &&
          delegatedPatternsFilter.withinSubjectDomain(anchor.value)));

      const filterOperators: StemsOperatorStream[] = [];
      if (constantAnchorsInScope) {
        // Whether every covered base operator drops the block's later parts when storing them. Otherwise
        // (a chain, where some pattern binds only part of the anchors) the controller drops the results
        // holding such a part instead, once they bind all anchors
        let everyOperatorFilters = true;
        for (const operatorIndex of operationToOperatorIndex) {
          const coveredOperator = operatorIndex === -1 ? undefined : this.stemsIterators[operatorIndex];
          // TODO: How to deal with composite too?
          // Only base operators (covering a single operation) can be deduplicated this way:
          // a composite operator covering multiple operations is not fully replaced by this one.
          // TODO: Important for micro-benchmark!
          if (!coveredOperator || coveredOperator.operations.length !== 1) {
            everyOperatorFilters = false;
            continue;
          }

          if (decidingVariables.every(
            (variable: RDF.Term) => coveredOperator.variables.some(
              (variableInner) => variable.equals(variableInner))
          )){
            // Only add filters to operators where all anchor variables, and the bound variable of a
            // bound request, can be satisfied by a produced binding
            coveredOperator.addDelegatedPatternFilter(
              delegatedPatternsFilter
            );
            filterOperators.push(coveredOperator);
          } else {
            everyOperatorFilters = false;
          }
        }

        if (!everyOperatorFilters){
          this.delegatedPatternsFilters.add(delegatedPatternsFilter);
        }
      }

      stemsOperatorStream.claim ??= new CompositeClaim();
      stemsOperatorStream.claim.addDomain(
        metadata.authoritativeDomain,
        anchorVariables.map(anchor => anchor.value),
        constantAnchorsInScope,
        filterOperators,
        delegatedPatternsFilter.registeredAt,
        bound,
      );
    }
  }

  /**
   * For the base operator holding the most tuples binding the named variable, how many of its tuples bind
   * it to one of the given values (keyed by boundValueKey), and how many it holds in total. The share
   * estimates how selective binding the variable to those values is.
   */
  /**
   * Calls the listener with every tuple a base operator (not a composite resource) accepted by the
   * selection has stored and stores from now on, for the operators there are and those added later.
   */
  public onBaseTuples(select: (operator: StemsOperatorStream) => boolean, listener: (item: Bindings) => void): void {
    const attach = (operator: StemsOperatorStream): void => {
      if (!operator.isCompositeResource && select(operator)) {
        operator.forEachStoredTuple(listener);
        operator.storedListeners.push(listener);
      }
    };
    for (const operator of this.stemsIterators) {
      attach(operator);
    }
    this.baseTupleListeners.push(attach);
  }

  private readonly baseTupleListeners: ((operator: StemsOperatorStream) => void)[] = [];

  public valueSelectivity(variable: string, values: Set<string>): { matching: number; total: number } {
    let best = { matching: 0, total: 0 };
    for (const operator of this.stemsIterators) {
      if (operator.isCompositeResource) {
        continue;
      }
      const counts = operator.countTuplesWithValues(variable, values);
      if (counts !== undefined && counts.total > best.total) {
        best = counts;
      }
    }
    return best;
  }

  public override _end(): void {
    if (!this.loggedEndEvent && this.timeseries) {
      const finalStatistics = this.buildStatistics();
      finalStatistics.timeToUpdateRouting = this.timeUpdatingRouting;
      if (StemsControllerStream.CLAIM_DIRECTED_ROUTING && !StemsControllerStream.VIRTUAL_COMPOSITES) {
        (<Record<string, unknown>> <unknown> finalStatistics).claimDirectedRouting = {
          skippedComposite: this.nClaimSkippedComposite,
          skippedBase: this.nClaimSkippedBase,
          droppedDeclined: this.nClaimDroppedDeclined,
        };
      }
      this.timeseries.finish(this.joinState(), finalStatistics);
      if (process.env.STEMS_TIMESERIES_LOG === '1') {
        process.stderr.write(`[stems-timeseries] ${JSON.stringify(this.timeseries.statistics)}\n`);
      }
      // Without indentation: it puts every number on a line of its own, several times the size
      this.logger?.debug(JSON.stringify(this.timeseries.statistics), this.logContext);
      this.loggedEndEvent = true;
    }
    for (const it of this.stemsIterators) {
      it.destroy();
    }
    super._end();
  }

  public override read(): null | Bindings {
    this.inRead = true;
    try {
      return this.readOperators();
    } finally {
      this.inRead = false;
    }
  }

  /**
   * The operators in the order a pass reads them: composite operators first. A composite's tuples
   * already cover several join entries, so reading them early lets results come from the composite
   * instead of being rebuilt from base tuples (and then pruned as already covered).
   */
  private operatorsInReadOrder(): StemsOperatorStream[] {
    return [
      ...this.stemsIterators.filter(operator => operator.isCompositeResource),
      ...this.stemsIterators.filter(operator => !operator.isCompositeResource),
    ];
  }

  private readOperators(): null | Bindings {
    while (true) {
      let item: Bindings | null = null;
      let producedResults = false;
      for (const eddieIterator of this.operatorsInReadOrder()) {
        // A base operator gives one item per pass; a composite operator is read until it has nothing
        // ready, so its tuples never wait behind base tuples. Inside this loop, `continue` moves on to the
        // next operator for a base operator, and to the next item of the same operator for a composite.
        const drain = StemsControllerStream.DRAIN_COMPOSITES && eddieIterator.isCompositeResource;
        for (let first = true; first || drain; first = false) {
          item = eddieIterator.read();
          if (item === null) {
            break;
          }
          // console.log((<Bindings>item).getContext())
          this.bindingsSinceUpdate++;
          this.bindingsTotal++;

          producedResults = true;

          const partialResultMetadata = item.getContextEntry(stemsContextKeys.stemsMetadata)!;
          const nextRoutes = this.routingTable[partialResultMetadata.done];

          // Filter before returning, as complete results could also need to
          // be filtered to prevent duplicates
          if (this.delegatedPatternsFilters.size > 0 && this.delegatedPatternsFilters.shouldFilter(
            item,
            partialResultMetadata.done,
            partialResultMetadata.crMask,
            partialResultMetadata.partTimestamps ?? [],
            this.crDoneMask(partialResultMetadata.crMask),
          )) {
            continue;
          }

          // All done bits equal to 1 (terminal state)
          if (nextRoutes === undefined || nextRoutes.length === 0) {
            this.resultsTotal++;
            return item;
          }

          // Fast-path: When only a single route exists (e.g. pure base execution without CRs)
          if (nextRoutes.length === 1 && partialResultMetadata.pendingCrIndex === undefined) {
            const route = nextRoutes[0];
            if (route.length > 0) {
              const nextStep = route[0];
              this.stemsIterators[nextStep.next].push({
                item,
                joinVars: nextStep.joinVars,
              });
            }
          } else {
            this.routeAlternatives(item, partialResultMetadata, nextRoutes);
          }

          if (this.bindingsSinceUpdate >= this.routingUpdateFrequency) {
            const start = performance.now();
            this.routingTable = this.router.updateRouteTable(this.stemsIterators, this.routingTable);
            const end = performance.now();
            this.timeUpdatingRouting += end - start;
            this.timeseries?.endInterval(this.joinState(), end - start);

            this.bindingsSinceUpdate = 0;
          }
        }
      }

      // Every source has ended and a whole pass over the operators produced nothing: no operator holds
      // anything left to process, so the join is done. That the last operator of the pass returned
      // nothing is not enough: an item read earlier in the same pass may have been routed into the
      // buffer of an operator the pass had already visited.
      if (this.endTuples && !producedResults) {
        this._end();
        return null;
      }

      if (this.done || !producedResults) {
        this.readable = false;
        return null;
      }
    }
  }

  /**
   * The join entries the CRs in the mask answer: the union of their blocks.
   */
  protected crDoneMask(crMask: number): number {
    let mask = 0;
    for (const index of getSetBitIndexes(crMask)) {
      mask = mergeMasks(mask, this.stemsIterators[index].doneBitMask);
    }
    return mask;
  }

  /**
   * Routes a tuple whose state offers alternative routes, one over the base operators and one per
   * composite resource (CR) that can still be joined.
   *
   * While all routes agree on the next operator, a single copy follows them and the choice between
   * them is deferred (lazy branching). Once they diverge, every route gets its own copy, and the
   * copies are made to produce disjoint results by what each records about the CRs offered here:
   * - the copy on the base route declines all of them;
   * - the copy on the route of CR j declines those with a lower index, and is bound for j until it
   *   joins it, keeping it from the base operators j replaces.
   * Any two copies then differ on some CR that one joins and the other never does. The index
   * order lets a copy bound for j still join higher-indexed CRs afterwards, so every combination
   * of disjoint CRs is produced by exactly one copy.
   */
  protected routeAlternatives(
    item: Bindings,
    metadata: IStemsBindingsMetadata,
    nextRoutes: IStemsRoutingEntry[][],
  ): void {
    const declined = metadata.declinedCrMask ?? 0;
    const forbidden = metadata.forbiddenBaseMask ?? 0;
    const pending = metadata.pendingCrIndex;

    // Patterns of the CRs this copy may still join. A copy bound for a CR must not reach it through
    // one of these, as it would lose the CR replacing that operator, and the copy taking that CR
    // declined the one this copy is bound for
    let joinableCrPatterns = 0;
    for (const operator of this.stemsIterators) {
      if (operator.isCompositeResource &&
          isDisjointMask(declined, bitForIndex(operator.operatorIndex)) &&
          isDisjointMask(metadata.done, operator.doneBitMask)) {
        joinableCrPatterns = mergeMasks(joinableCrPatterns, operator.doneBitMask);
      }
    }

    let steps: IStemsRoutingEntry[] = [];
    // Per step, the CR its copy is for, undefined for the base route
    let stepCrs: (number | undefined)[] = [];
    let offeredCrMask = 0;
    for (const route of nextRoutes) {
      if (route.length === 0) {
        continue;
      }
      let step = route[0];
      if (step.crIndex !== undefined && step.next !== step.crIndex &&
          !isDisjointMask(joinableCrPatterns, this.stemsIterators[step.next].doneBitMask)) {
        step = route.find(entry => entry.next === step.crIndex) ?? step;
      }
      // A copy bound for a CR follows only that CR's route, as every other route either joins an
      // operator the CR replaces or decides on a CR this copy was not split for
      if (pending !== undefined && step.crIndex !== pending) {
        continue;
      }
      const targetOp = this.stemsIterators[step.next];
      if (step.next !== pending && !isDisjointMask(forbidden, targetOp.doneBitMask)) {
        continue;
      }
      const stepCrIndex = step.crIndex ?? (targetOp.isCompositeResource ? targetOp.operatorIndex : undefined);
      if (stepCrIndex !== undefined) {
        if (!isDisjointMask(declined, bitForIndex(stepCrIndex))) {
          continue;
        }
        offeredCrMask = mergeMasks(offeredCrMask, bitForIndex(stepCrIndex));
      }
      steps.push(step);
      stepCrs.push(step.crIndex);
    }

    if (StemsControllerStream.CLAIM_DIRECTED_ROUTING) {
      const kept = this.claimDirectedSteps(item, metadata, stepCrs, offeredCrMask);
      if (kept === undefined) {
        return;
      }
      if (kept.length < steps.length) {
        steps = kept.map(i => steps[i]);
        stepCrs = kept.map(i => stepCrs[i]);
      }
    }

    let targetsMask = 0;
    let multipleTargets = false;
    for (const step of steps) {
      const targetBit = bitForIndex(step.next);
      multipleTargets ||= targetsMask !== 0 && isDisjointMask(targetsMask, targetBit);
      targetsMask = mergeMasks(targetsMask, targetBit);
    }

    if (!multipleTargets) {
      // All routes agree on the next operator, so nothing is decided yet
      if (steps.length > 0) {
        this.stemsIterators[steps[0].next].push({ item, joinVars: steps[0].joinVars });
      }
      return;
    }

    for (const step of steps) {
      const copy: IStemsBindingsMetadata = { ...metadata };
      if (step.crIndex === undefined) {
        copy.declinedCrMask = mergeMasks(declined, offeredCrMask);
      } else {
        copy.declinedCrMask = mergeMasks(declined, offeredCrMask & (bitForIndex(step.crIndex) - 1));
        if (step.next !== step.crIndex) {
          copy.forbiddenBaseMask = mergeMasks(forbidden, step.crDoneBitMask ?? 0);
          copy.pendingCrIndex = step.crIndex;
        }
      }
      this.stemsIterators[step.next].push({
        item: item.setContextEntry(stemsContextKeys.stemsMetadata, copy),
        joinVars: step.joinVars,
      });
    }
  }

  /**
   * Claim-directed routing: of the copies a split would make (one per step, for the CR in stepCrs or for
   * the base route when undefined), the indexes of those that can still produce a result, or undefined
   * when the tuple itself cannot.
   * - The copy for a CR is not made when, by its claim, the CR holds no tuple this one can join.
   * - A copy completes the block of every CR it declines over the base operators: the base copy declines
   *   all CRs offered here, the copy for CR k those offered with a lower index. It is not made when
   *   baseCanComplete shows that cannot be done for one of them.
   * - For the same reason, a tuple that declined such a CR earlier is dropped.
   */
  protected claimDirectedSteps(
    item: Bindings,
    metadata: IStemsBindingsMetadata,
    stepCrs: (number | undefined)[],
    offeredCrMask: number,
  ): number[] | undefined {
    for (const crIndex of getSetBitIndexes(metadata.declinedCrMask ?? 0)) {
      if (!this.baseCanComplete(item, metadata.done, this.stemsIterators[crIndex])) {
        this.nClaimDroppedDeclined++;
        return undefined;
      }
    }
    let blockedMask = 0;
    for (const crIndex of getSetBitIndexes(offeredCrMask)) {
      if (!this.baseCanComplete(item, metadata.done, this.stemsIterators[crIndex])) {
        blockedMask = mergeMasks(blockedMask, bitForIndex(crIndex));
      }
    }
    const kept: number[] = [];
    for (const [ i, crIndex ] of stepCrs.entries()) {
      if (crIndex === undefined) {
        if (blockedMask !== 0) {
          this.nClaimSkippedBase++;
          continue;
        }
      } else {
        const claim = this.stemsIterators[crIndex].claim;
        if (claim && !claim.canJoin(item)) {
          this.nClaimSkippedComposite++;
          continue;
        }
        if (!isDisjointMask(blockedMask, bitForIndex(crIndex) - 1)) {
          this.nClaimSkippedBase++;
          continue;
        }
      }
      kept.push(i);
    }
    return kept;
  }

  /**
   * Whether a tuple never joining the given CR can still complete the CR's block. Only a negative answer
   * is certain, and it needs all of the following:
   * - the tuple binds every anchor of the block within one domain of the CR whose filters are registered,
   *   so a mapping completing the block within that domain is dropped from then on;
   * - no other CR that could still join the tuple covers part of the block, as its tuples are not filtered;
   * - one of the base operators that drops them on insertion, and that the tuple has yet to join, holds no
   *   tuple for these anchors. Such a tuple was stored before the filter was, and the CR's tuple for it may
   *   then have been pruned as already covered (see StemsOperatorStream#isCoveredByProducedBaseTuples).
   */
  protected baseCanComplete(item: Bindings, done: number, cr: StemsOperatorStream): boolean {
    const claim = cr.claim;
    const operators = claim?.baseFilterOperators;
    if (!claim || operators === undefined || claim.filteredDomainOfAll(item) === undefined) {
      return true;
    }
    for (const other of this.stemsIterators) {
      if (other !== cr && other.isCompositeResource &&
        !isDisjointMask(other.doneBitMask, cr.doneBitMask) && isDisjointMask(other.doneBitMask, done) &&
        (!other.claim || other.claim.canJoin(item))) {
        return true;
      }
    }
    // Without an operator dropping the block's parts when storing them, the base operators complete it
    // within the domain from parts stored before the claim was registered, which this does not track
    if (operators.length === 0) {
      return true;
    }
    return operators.every(operator => !isDisjointMask(done, operator.doneBitMask) ||
      operator.mayHoldTupleOn(item, claim.anchorVars!));
  }

  /**
   * The state of the join as the timeseries records it.
   */
  private joinState(): IStemsJoinState {
    return {
      operators: this.stemsIterators,
      routingTable: this.routingTable,
      bindings: this.bindingsTotal,
      results: this.resultsTotal,
    };
  }

  public buildStatistics(): IAdaptivePlanStatistics {
    const { fullOrders, partialOrders } = this.buildPlanSummary();
    const {
      producedTuples,
      producedJoinResults,
      producedIntermediateResults,
    } = this.getProducedTuplesSummary();
    const operatorSummaries = this.getOperatorSummary(producedTuples);
    const executionStatistics: IAdaptivePlanStatistics = {
      fullOrderStatistics: fullOrders,
      partialOrderStatistics: partialOrders,
      operatorSummaries,
      totalIntermediate: producedIntermediateResults,
      fanOut: producedIntermediateResults / producedJoinResults,
      reduction: producedIntermediateResults / producedTuples.reduce((acc, curr) => acc + curr, 0),
    };
    return executionStatistics;
  }

  private getOperatorSummary(producedTuples: number[]): IStatsOperators[] {
    const operatorSummaries: IStatsOperators[] = [];
    for (let i = 0; i < this.stemsIterators.length; i++) {
      operatorSummaries.push({
        producedTuples: producedTuples[i],
        timeEmpty: this.stemsIterators[i].timeEmpty,
        timeNonEmpty: this.stemsIterators[i].timeNonEmpty,
        emptyReads: this.stemsIterators[i].nFailedReads,
        nonEmptyReads: this.stemsIterators[i].nSuccessReads,
        filteredByAuthoritativeSource: this.stemsIterators[i].nFilteredByAuthoritativeSource,
        prunedAsAlreadyCovered: this.stemsIterators[i].nPrunedAsAlreadyCovered,
      });
    }
    return operatorSummaries;
  }

  private getProducedTuplesSummary(): IProducedTupleSummary {
    const producedTuples: number[] = <number[]> Array.from({ length: this.stemsIterators.length }).fill(0);
    let producedJoinResults = 0;
    let producedIntermediateResults = 0;
    const orderSelectivities = this.stemsIterators.map(it => it.selectivitiesOrders);
    for (const orderSelectivity of orderSelectivities) {
      for (const [ key, value ] of Object.entries(orderSelectivity)) {
        const orderAsArray = key.split(',').map(s => Number.parseInt(s.trim(), 10));
        // Singleton orders mean it only passed one operator: the one it was produced by
        if (orderAsArray.length === 1) {
          // The in value denotes the number of tuples with that signature, which is equal
          // to the number of tuples the triple pattern associated with the operator
          // produced
          producedTuples[orderAsArray[0]] += value.in;
        }
        // Last iterator isn't in the key signature as it is implied by the index of the
        // eddies iterator
        if (orderAsArray.length === this.stemsIterators.length - 1) {
          producedJoinResults += value.out;
        } else {
          producedIntermediateResults += value.out;
        }
      }
    }
    return { producedTuples, producedJoinResults, producedIntermediateResults };
  }

  private buildPlanSummary(): IPlanSummary {
    const orderSelectivities = this.stemsIterators.map(it => it.selectivitiesOrders);
    const fullOrderSize = this.stemsIterators.length;
    const fullOrders: IPlanStatistic[] = [];
    const coveredOrders: Set<string> = new Set();

    // First find all full orders in the execution information
    for (const [ i, orderSelectivity ] of orderSelectivities.entries()) {
      const fullSelectivities = this.extractOrderSignaturesAtSize(orderSelectivity, fullOrderSize);
      for (const fullSelectivity of fullSelectivities) {
        const orderPlanStatistic = this.createPlanStatistic(fullSelectivity, orderSelectivity, i);
        fullOrders.push(orderPlanStatistic);
        coveredOrders.add(fullSelectivity);
      }
    }

    // Backtrack through the order to get the order's characteristics
    for (const fullOrder of fullOrders) {
      this.backtrackOrder(fullOrder, orderSelectivities, coveredOrders);
    }

    // After summarising all full orders, we turn to partial orders that
    // never produced results.
    const partialOrders = [];
    for (let i = fullOrderSize - 1; i > 1; i--) {
      for (let j = 0; j < orderSelectivities.length; j++) {
        const partialSignatures = this.extractOrderSignaturesAtSize(orderSelectivities[j], i);
        for (const partialSignature of partialSignatures) {
          if (!coveredOrders.has(partialSignature)) {
            const orderPlanStatistic = this.createPlanStatistic(partialSignature, orderSelectivities[j], j);
            this.backtrackOrder(orderPlanStatistic, orderSelectivities, coveredOrders);
            partialOrders.push(orderPlanStatistic);
          }
        }
      }
    }
    return { fullOrders, partialOrders };
  }

  private backtrackOrder(
    fullOrder: IPlanStatistic,
    orderSelectivities: Record<string, ISelectivityData>[],
    coveredOrders: Set<string>,
  ): void {
    let orderArray = [ ...fullOrder.order ];
    while (orderArray.length > 1) {
      // Const precedingOrderString = this.backtrackOrder(fullOrder, orderSelectivities);
      // Get preceding operator
      const currentOperator = orderArray.at(-1)!;
      const selectivitiesCurrentOperator = orderSelectivities[currentOperator];

      // Create the preceding order array (the 'state' before the current step)
      const precedingOrder = orderArray.slice(0, -1);
      const precedingOrderString = precedingOrder.join(',');
      const selectivityOrder = selectivitiesCurrentOperator[precedingOrderString];
      fullOrder.totalIntermediate += selectivityOrder.in;

      fullOrder.orderElements[precedingOrderString] = {
        orderSignature: precedingOrder,
        in: selectivityOrder.in,
        out: selectivityOrder.out,
        selectivity: selectivityOrder.out / selectivityOrder.in,
      };
      coveredOrders.add(precedingOrderString);
      orderArray = precedingOrder;
    }
  }

  private createPlanStatistic(
    key: string,
    orderSelectivitiesOperator: Record<string, ISelectivityData>,
    idxOperator: number,
  ): IPlanStatistic {
    const orderAsArray = key.split(',').map(s => Number.parseInt(s.trim(), 10));
    orderAsArray.push(idxOperator);
    const inFullOrder = orderSelectivitiesOperator[key].in;
    const outFullOrder = orderSelectivitiesOperator[key].out;

    const orderPlanStatistic: IPlanStatistic = {
      order: orderAsArray,
      orderElements: {
        [key]: {
          orderSignature: orderAsArray,
          in: inFullOrder,
          out: outFullOrder,
          selectivity: outFullOrder / inFullOrder,
        },
      },
      totalIntermediate: inFullOrder,
      totalOutput: outFullOrder,
    };
    return orderPlanStatistic;
  }

  private extractOrderSignaturesAtSize(
    selectivities: Record<string, any>,
    size: number,
  ): string[] {
    return Object.keys(selectivities).filter((key) => {
      // Split the key by comma to count the hops
      const hops = key.split(',');

      // A full order contains n - 1 indices, as the last is not included
      if (hops.length !== size - 1) {
        return false;
      }
      return true;
    });
  }
}

export const stemsContextKeys = {
  stemsMetadata: new ActionContextKey<IStemsBindingsMetadata>('stemsMetadata'),
};

export interface ITimestampGenerator {
  next: () => number;
}

export class TimestampGenerator implements ITimestampGenerator {
  private counter = 0;

  public next(): number {
    return this.counter++;
  }
}

export interface IStemsBindingsMetadata {
  /**
   * Bitmask representing which query operations (triple patterns / subqueries) have been completed.
   */
  done: number;
  /**
   * Arrival timestamp from TimestampGenerator of the original source tuple that initiated this result.
   */
  timestamp: number;
  /**
   * Per join entry (by operator index) this result has joined, the timestamp of the stored tuple it
   * joined for it. A composite resource's tuple counts for every join entry it covers. Used to decide
   * which route produces a claimed block's solution (see DelegatedPatternsFilter#registeredAt).
   */
  partTimestamps?: number[];
  /**
   * Order of operator indexes visited during the evaluation of this intermediate result.
   */
  order: number[];
  /**
   * The composite resources involved in producing this binding
   */
  crMask: number;
  /**
   * Exclusion bitmask.
   * If this tuple branched down an alternative route targeting a Composite Resource (CR),
   * forbiddenBaseMask contains the bitmasks of the base operators replaced by that CR.
   * Any subsequent routing step whose target operator overlaps with this mask is pruned,
   * excluding competing overlapping CRs.
   */
  forbiddenBaseMask?: number;
  /**
   * Operator index of the CR this tuple is bound for, set when it branched onto that CR's route
   * through an intermediate base operator and cleared once it joins the CR.
   */
  pendingCrIndex?: number;
  /**
   * Bits (by operator index) of the CRs this tuple declined when it branched away from their
   * routes. It never joins them, as a copy that took their route produces those results.
   */
  declinedCrMask?: number;
  /**
   * Operator index of the most recently joined Composite Resource.
   */
  lastCrIndex?: number;
}
