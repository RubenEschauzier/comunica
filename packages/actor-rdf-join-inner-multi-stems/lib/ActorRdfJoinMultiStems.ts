import type { MediatorHashBindings } from '@comunica/bus-hash-bindings';
import type {
  IActionRdfJoin,
  IActorRdfJoinArgs,
  IActorRdfJoinOutputInner,
  IActorRdfJoinTestSideData,
  MediatorRdfJoin,
} from '@comunica/bus-rdf-join';
import { ActorRdfJoin } from '@comunica/bus-rdf-join';
import type { MediatorRdfJoinEntriesSort } from '@comunica/bus-rdf-join-entries-sort';
import { KeysInitQuery, KeysMergeBindingsContext, KeysRdfJoin, KeysStatistics } from '@comunica/context-entries';
import type { TestResult } from '@comunica/core';
import { failTest, passTestWithSideData } from '@comunica/core';
import type { IMediatorTypeJoinCoefficients } from '@comunica/mediatortype-join-coefficients';
import type {
  BindingsStream,
  ComunicaDataFactory,
  IActionContext,
  IJoinEntry,
  IJoinEntryWithMetadata,
} from '@comunica/types';
import type * as RDF from '@rdfjs/types';
import { DataFactory } from 'rdf-data-factory';
import { Algebra, AlgebraFactory, algebraUtils } from '@comunica/utils-algebra';
import { toAst } from '@traqula/algebra-sparql-1-2';
import type { Algebra as TraqulaAlgebra } from '@traqula/algebra-transformations-1-2';
import { traqulaIndentation } from '@traqula/core';
import { Generator } from '@traqula/generator-sparql-1-2';

import { StemsControllerStream, TimestampGenerator } from './StemsControllerStream';
import { StemsTimeseries } from './StemsTimeseries';
import type { JoinFunction } from './StemsOperatorStream';
import { StemsOperatorStream } from './StemsOperatorStream';
import type { IStemsRouterFactory } from './routers/BaseRouter';
import { AdaptiveJoinController } from '../../actor-context-preprocess-set-stems-adaptive-join-controller/lib/AdaptiveJoinController';
import { StemsAdaptiveJoinComponent } from '@comunica/actor-context-preprocess-set-stems-adaptive-join-controller/lib/StemsAdaptiveJoinComponent';
import { bitForIndex } from './utils/BitUtils';
import { computePairwiseJoinVariables, hasCartesianProduct } from './utils/JoinVariables';
import { Bindings } from '@comunica/utils-bindings-factory';

/**
 * A comunica Inner Multi Stems RDF Join Actor.
 */
export class ActorRdfJoinMultiStems extends ActorRdfJoin<IActorRdfJoinMultiStemsTestSideData> {
  public readonly mediatorHashBindings: MediatorHashBindings;
  public readonly mediatorJoinEntriesSort: MediatorRdfJoinEntriesSort;
  public readonly mediatorJoin: MediatorRdfJoin;
  public readonly routerFactory: IStemsRouterFactory;
  public readonly routerUpdateFrequency: number;

  private readonly DF = new DataFactory();
  private readonly statisticsAlgebraFactory = new AlgebraFactory(this.DF);
  private readonly sparqlGenerator = new Generator({ [traqulaIndentation]: -1, indentInc: 0 });

  public constructor(args: IActorRdfJoinMultiStemsArgs) {
    super(args, {
      logicalType: 'inner',
      physicalName: 'multi-stems',
      limitEntries: 3,
      limitEntriesMin: true,
      canHandleUndefs: true,
      isLeaf: false,
    });
    this.mediatorJoinEntriesSort = args.mediatorJoinEntriesSort;
    this.mediatorJoin = args.mediatorJoin;
    this.mediatorHashBindings = args.mediatorHashBindings;
    this.routerFactory = args.routerFactory;
    this.routerUpdateFrequency = args.routerUpdateFrequency;
  }

  /**
   * Order the given join entries using the join-entries-sort bus.
   * @param {IJoinEntryWithMetadata[]} entries An array of join entries.
   * @param context The action context.
   * @return {IJoinEntryWithMetadata[]} The sorted join entries.
   */
  public async sortJoinEntries(
    entries: IJoinEntryWithMetadata[],
    context: IActionContext,
  ): Promise<IJoinEntryWithMetadata[]> {
    return (await this.mediatorJoinEntriesSort.mediate({ entries, context })).entries;
  }

  public override async test(
    action: IActionRdfJoin,
  ): Promise<TestResult<IMediatorTypeJoinCoefficients, IActorRdfJoinMultiStemsTestSideData>> {
    if (action.context.get(KeysRdfJoin.joinEntriesAdaptiveJoinResult)) {
      return failTest(`${this.name} can not be invoked recursively.`);
    }
    return super.test(action);
  }

  protected async getOutput(
    action: IActionRdfJoin,
    sideData: IActorRdfJoinMultiStemsTestSideData,
  ): Promise<IActorRdfJoinOutputInner> {
    const skipLog = action.context.get(KeysStatistics.skipStatisticTracking);
    const logger = ActorRdfJoinMultiStems.getContextLogger(action.context);
    
    const componentStatistics = action.context.get(KeysStatistics.adaptiveJoinStatistics);
    const queryString = action.context.get(KeysStatistics.originalQueryString);

    const adaptiveJoinController = action.context.get(KeysRdfJoin.adaptiveJoinController);

    let { metadatas } = sideData;
    metadatas = [ ...metadatas ];

    // By sorting the entries and selecting the minimal "not done" entry we route bindings
    // to the streams with smallest cardinality first by default (before adaptivity)
    const sortedEntries: IJoinEntryWithMetadata[] = await this.sortJoinEntries(action.entries
      .map((entry, i) => ({ ...entry, metadata: metadatas[i] })), action.context);

    const { hashFunction } = await this.mediatorHashBindings.mediate({ context: action.context });
    const timestampGenerator = new TimestampGenerator();
    
    // TODO: Treat connected components as sub queries for derived resources, so when a derived resource comes
    // in we test containment in each component, as we don't want to deal with connecting unconnected components etc
    const connectedComponents = ActorRdfJoin.findConnectedComponentsInJoinGraph(sortedEntries);

    const eddieControllerStreams = [];
    const eddieEntriesInput: IJoinEntryWithMetadata[][] = [];
    for (const [ componentIndex, connectedComponentEntries ] of connectedComponents.entries.entries()) {
      const entriesJoinVariables: RDF.Variable[][][] = await this.getJoinVariables(connectedComponentEntries);
      // Not only an entry sharing no variable with any other: groups of entries each connected inside, but only
      // through a constant to each other, are joined as a cartesian product as well
      const componentHasCartesian = hasCartesianProduct(await Promise.all(connectedComponentEntries
        .map(async entry => (await entry.output.metadata()).variables.map(x => x.variable))));
      const stemOperators: StemsOperatorStream[] = [];
      const inputStreams = [];

      for (const [ i, entry ] of connectedComponentEntries.entries()) {
        stemOperators.push(
          new StemsOperatorStream(
            entry.output.bindingsStream,
            timestampGenerator,
            hashFunction,
            <JoinFunction> ActorRdfJoin.joinBindings,
            i,
            bitForIndex(i),
            [ entry.operation ],
            (await entry.output.metadata()).variables.map(x => x.variable),
            this.getComponentSubjectIRIs(entry),
            entriesJoinVariables[i],
            componentHasCartesian,
          ),
        );
        inputStreams.push(entry);
      }
      const router = this.routerFactory.createRouter();

      // Every connected component runs its own controller and counts its bindings on its own, so
      // each gets its own statistics, holding the operations it covers so that they can be matched
      // back to the part of the query they describe
      let timeseries: StemsTimeseries | undefined;
      // STEMS_TIMESERIES_LOG=1 records it without statistics being asked for, and writes it to stderr at the end
      if ((componentStatistics || process.env.STEMS_TIMESERIES_LOG === '1') && !skipLog) {
        timeseries = new StemsTimeseries(
          connectedComponentEntries.map(entry => this.operationToSparql(entry.operation)),
          operations => this.operationToSparql(operations.length === 1 ?
            operations[0] :
            this.statisticsAlgebraFactory.createJoin(operations)),
        );
        componentStatistics?.push(timeseries.statistics);
      }

      let logContext: Record<string, any> | undefined;
      if (logger && !skipLog) {
        logContext = {
          query: queryString,
          component: componentIndex,
          componentEntries: connectedComponentEntries.length,
        };
      }

      const controllerStream = new StemsControllerStream(
        stemOperators,
        router,
        this.routerUpdateFrequency,
        timeseries,
        logger,
        logContext,
      );

      eddieControllerStreams.push(controllerStream);
      eddieEntriesInput.push(inputStreams);

      if (adaptiveJoinController){
        const component = new StemsAdaptiveJoinComponent(
          {
            id: 0,
            joinEntries: connectedComponentEntries,
            stemsControllerStream: controllerStream,
            router,
            timestampGenerator,
            hashFn: hashFunction,
            joinFn: <JoinFunction> ActorRdfJoin.joinBindings,
            dataFactory: new DataFactory(),
            metadata: {},
            hasCartesian: componentHasCartesian,
          }
        );
        adaptiveJoinController.registerComponent(component);

        controllerStream.on('end', () => {
          component.finalize();
          adaptiveJoinController.unregisterComponent(component);
        });
      }
    }

    // In most cases, we will have 1 connected component (no cart joins) and we just return the
    // controller as join result
    if (eddieControllerStreams.length === 1) {
      return {
        result: {
          type: 'bindings',
          bindingsStream: <BindingsStream><any>eddieControllerStreams[0],
          metadata: async() => await this.constructResultMetadata(
            action.entries,
            await ActorRdfJoin.getMetadatas(action.entries),
            action.context,
          ),
        },
      };
    }
    
    const dataFactory: ComunicaDataFactory = action.context.getSafe(KeysInitQuery.dataFactory);
    const algebraFactory = new AlgebraFactory(dataFactory);
    const connectedComponentEntries = [];
    for (const [ i, eddieControllerStream ] of eddieControllerStreams.entries()) {
      // Construct metadata from the entries joined by the controller stream.
      const controllerAsEntry: IJoinEntry = {
        output: {
          bindingsStream: <BindingsStream><unknown>eddieControllerStream,
          type: 'bindings',
          metadata: async() => await this.constructResultMetadata(
            eddieEntriesInput[i],
            await ActorRdfJoin.getMetadatas(eddieEntriesInput[i]),
            action.context,
          ),
        },
        operation: algebraFactory
          .createJoin(eddieEntriesInput[i].map(x => x.operation), false),
      };
      connectedComponentEntries.push(controllerAsEntry);
    }
    return {
      result: await this.mediatorJoin.mediate({
        type: action.type,
        entries: connectedComponentEntries,
        context: action.context.set(KeysRdfJoin.joinEntriesAdaptiveJoinResult, true),
      }),
    };
  }

  protected async getJoinCoefficients(
    action: IActionRdfJoin,
    sideData: IActorRdfJoinTestSideData,
  ): Promise<TestResult<IMediatorTypeJoinCoefficients, IActorRdfJoinMultiStemsTestSideData>> {
    let { metadatas } = sideData;
    metadatas = [ ...metadatas ];
    // Determine the two smallest streams by sorting (e.g. via cardinality)
    const sortedEntries = await this.sortJoinEntries(action.entries
      .map((entry, i) => ({ ...entry, metadata: metadatas[i] })), action.context);
    metadatas = sortedEntries.map(entry => entry.metadata);

    return passTestWithSideData({
      iterations: 0,
      persistedItems: 0,
      blockingItems: 0,
      requestTime: 0,
    }, { ...sideData, sortedEntries });
  }

  protected getComponentSubjectIRIs(entry: IJoinEntryWithMetadata): RDF.NamedNode[] {
    const subjects = ActorRdfJoin.extractConstantSubjects(entry.operation);
    return [ ...subjects.values() ].map(x => this.DF.namedNode(x));
  }

  protected async getJoinVariables(entries: IJoinEntryWithMetadata[]): Promise<RDF.Variable[][][]> {
    // For each entry, we determine the variables that overlap with other entries.
    // As some entries are joined on multiple variables, each join variable entry is an array.
    const variableSets = await Promise.all(
      entries.map(async entry => (await entry.output.metadata()).variables.map(x => x.variable)),
    );
    return computePairwiseJoinVariables(variableSets);
  }

  /**
   * A representation of a join entry for the statistics, which are serialized as JSON.
   *
   * The operation itself cannot be kept there: its metadata can refer back to itself, which makes
   * serializing the statistics throw. Its SPARQL is what identifies it to a reader anyway. A join
   * entry is not a query on its own, so it is projected on its variables to be translated, and an
   * operation that cannot be translated is represented by its type.
   */
  protected operationToSparql(operation: Algebra.Operation): string {
    try {
      const query = this.statisticsAlgebraFactory.createProject(operation, algebraUtils.inScopeVariables(operation));
      return this.sparqlGenerator.generate(toAst(<TraqulaAlgebra.Operation> <unknown> query))
        .replaceAll(/\s+/gu, ' ')
        .trim();
    } catch {
      return operation.type;
    }
  }
}

export interface IActorRdfJoinMultiStemsArgs extends IActorRdfJoinArgs<IActorRdfJoinMultiStemsTestSideData> {
  /**
   * The mediator for hashing bindings.
   */
  mediatorHashBindings: MediatorHashBindings;
  /**
   * The join entries sort mediator
   */
  mediatorJoinEntriesSort: MediatorRdfJoinEntriesSort;
  /**
   * A mediator for joining Bindings streams (TEMP)
   */
  mediatorJoin: MediatorRdfJoin;
  /**
   * The routing strategy used
   */
  routerFactory: IStemsRouterFactory;
  /**
   * Update frequency of routing table, lower values mean more routing policy switches
   */
  routerUpdateFrequency: number;
}

export interface IActorRdfJoinMultiStemsTestSideData extends IActorRdfJoinTestSideData {
  sortedEntries: IJoinEntryWithMetadata[];
}
