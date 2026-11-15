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
import { DelegatedPatternsFilter } from './filters/DelegatedPatternsFilter';
import { DelegatedPatternsFilterIndex } from './filters/DelegatedPatternsFilterIndex';
import { KeysMergeBindingsContext } from '@comunica/context-entries';
import type { StemsTimeseries, IStemsJoinState } from './StemsTimeseries';

export class StemsControllerStream extends AsyncIterator<Bindings> {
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
    this.timeseries?.addOperator(stemsOperatorStream, true);

    // Ensure that if the other streams are ended and we get a new stream the controller
    // stream stays open
    this.endTuples = false;
    if (stemsOperatorStream.readable){
      this.readable = true;
    }
    this.listenTo(stemsOperatorStream, opIndex);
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
          metadata.authoritativeDomain
      );
      
      // Constant anchors are decided once, here. In scope they are discharged and never
      // tested per binding again; out of scope the resource cannot answer this block at
      // all, so no filter is registered anywhere and the default operators keep every
      // mapping they produce for it.
      const constantAnchorsInScope = anchors.every(anchor =>
        anchor.termType === 'Variable' ||
        (anchor.termType === 'NamedNode' &&
          delegatedPatternsFilter.withinSubjectDomain(anchor.value)));

      if (constantAnchorsInScope) {
        let operatorCoversAllAnchors = false;
        for (const [ i, operatorIndex ] of operationToOperatorIndex.entries()) {
          const coveredOperator = operatorIndex === -1 ? undefined : this.stemsIterators[operatorIndex];
          // TODO: How to deal with composite too?
          // Only base operators (covering a single operation) can be deduplicated this way:
          // a composite operator covering multiple operations is not fully replaced by this one.
          // TODO: Important for micro-benchmark!
          if (!coveredOperator || coveredOperator.operations.length !== 1) {
            continue;
          }


          if (anchorVariables.every(
            (variable: RDF.Term) => coveredOperator.variables.some(
              (variableInner) => variable.equals(variableInner))
          )){
            // Only add filters to operators where all
            // anchorVariables can be satisfied by a produced binding
            coveredOperator.addDelegatedPatternFilter(
              delegatedPatternsFilter
            );
            operatorCoversAllAnchors = true;
          }
        }

        if (!operatorCoversAllAnchors){
          this.delegatedPatternsFilters.add(delegatedPatternsFilter);
        }
      }
    }
  }

  public override _end(): void {
    if (!this.loggedEndEvent && this.timeseries) {
      const finalStatistics = this.buildStatistics();
      finalStatistics.timeToUpdateRouting = this.timeUpdatingRouting;
      this.timeseries.finish(this.joinState(), finalStatistics);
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

  private readOperators(): null | Bindings {
    while (true) {
      let item: Bindings | null = null;
      let producedResults = false;
      for (const eddieIterator of this.stemsIterators) {
        item = eddieIterator.read();
        if (item === null) {
          continue;
        }
        // console.log((<Bindings>item).getContext())
        this.bindingsSinceUpdate++;
        this.bindingsTotal++;

        producedResults = true;

        const partialResultMetadata = item.getContextEntry(stemsContextKeys.stemsMetadata)!;
        const nextRoutes = this.routingTable[partialResultMetadata.done];

        // Filter before returning, as complete results could also need to
        // be filtered to prevent duplicates
        if (this.delegatedPatternsFilters.shouldFilter(
          item,
          partialResultMetadata.done,
          partialResultMetadata.crMask,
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

    const steps: IStemsRoutingEntry[] = [];
    let targetsMask = 0;
    let multipleTargets = false;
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
