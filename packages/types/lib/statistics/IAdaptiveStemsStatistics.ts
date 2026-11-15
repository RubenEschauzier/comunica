/**
 * The statistics of one connected component of a join.
 *
 * A join is executed as one controller per connected component, and the components run side by
 * side counting their bindings independently. Each therefore carries its own statistics, alongside
 * the operations it covers so that they can be told apart and matched back to the query.
 */
export interface IAdaptiveJoinComponentStatistics {
  /**
   * The join entries this component covers, as SPARQL. The operations themselves are not kept, as
   * their metadata can be circular and these statistics are serialized as JSON.
   */
  operations: string[];
  /**
   * How the component routed its tuples over the whole execution, interval by interval.
   */
  timeseries: IStemsTimeseries;
  /**
   * The summary of the routing orders at the end of the execution, once the component has ended.
   */
  final?: IAdaptivePlanStatistics;
}

/**
 * How a SteMs join routed its tuples, recorded at every routing table update and never thinned, so
 * that the join order the router chose, its quality and how it changed as data arrived can be
 * reconstructed over the whole execution.
 *
 * Every array has one entry per interval: the interval i runs from update i - 1 (or the start) to
 * update i, the last one from the last update to the end. Counts are per interval, not cumulative:
 * a cumulative count is the prefix sum. An operator, and a signature of it, first seen after the
 * start has zeros for the intervals before. Operators are numbered as in the controller: the join
 * entries first, then the composite resources in the order they were added.
 */
export interface IStemsTimeseries {
  /**
   * The operations of every operator, as SPARQL; a composite resource's are prefixed by 'COMPOSITE'.
   */
  operators: string[];
  /**
   * The interval in which every operator was added: 0 for the join entries.
   */
  addedAt: number[];
  /**
   * Per composite resource operator, the domains of the resources feeding it and the interval in
   * which each was added. Several resources answering the same operations feed one operator.
   */
  composites: Record<number, { domain: string; at: number }[]>;
  /**
   * The wall clock time the join started at (ms since the epoch).
   */
  startedAt: number;
  /**
   * The end of every interval, in ms since the join started.
   */
  t: number[];
  /**
   * The number of tuples processed by the join at the end of every interval.
   */
  bindings: number[];
  /**
   * The results the join produced in every interval.
   */
  results: number[];
  /**
   * The time spent updating the routing table at the end of every interval (ms): the cost of adapting.
   * 0 for the last interval, which ends without an update.
   */
  routingMs: number[];
  /**
   * Per operator, the tuples its own source produced in every interval: the data that arrived for it,
   * including the tuples then filtered or pruned.
   */
  arrived: Record<number, number[]>;
  /**
   * Per operator, the tuples of its source dropped in every interval because a composite resource
   * answers them instead.
   */
  filtered: Record<number, number[]>;
  /**
   * Per composite resource operator, its tuples dropped in every interval because the operators it
   * covers had produced them already.
   */
  pruned: Record<number, number[]>;
  /**
   * Per operator, per signature (the bit mask of the operators an intermediate result has passed),
   * the intermediate results it received (in) and the join results it produced from them (out) in
   * every interval. out / in is the selectivity of joining with this operator in that state, which
   * the routers decide on.
   */
  selectivity: Record<number, Record<number, { in: number[]; out: number[] }>>;
  /**
   * Per signature with more than one candidate next operator, the operator the routing table put
   * first at the end of every interval, which tuples in that state were sent to until the next
   * update. -1 where the signature had no choice yet.
   */
  chosen: Record<number, number[]>;
}

export interface IProducedTupleSummary {
  producedTuples: number[];
  producedJoinResults: number;
  producedIntermediateResults: number;
}

export interface IPlanSummary {
  fullOrders: IPlanStatistic[];
  partialOrders: IPlanStatistic[];
}
/**
 * Interface for summary statistics of the current state of execution
 */
export interface IAdaptivePlanStatistics {
  /**
   * Selectivity information on full tuple routing orders, full meaning
   * all operators are included in it
   */
  fullOrderStatistics: IPlanStatistic[];
  /**
   * Selectivity information on partial tuple routing orders
   */
  partialOrderStatistics: IPlanStatistic[];
  /**
   * Operator specific statistics
   */
  operatorSummaries: IStatsOperators[];
  /**
   * Total number of intermediate results produced at a given time
   */
  totalIntermediate: number;
  /**
   * Ratio of the number of produced results compared to intermediate results
   * showing the amount of 'extra' work is done
   */
  fanOut: number;
  /**
   * Ratio of matching triples compared to intermediate results. Showing how quickly
   * selective joins are executed
   */
  reduction: number;
  /**
   * Time it took to update routing table. This can be seen as the cost of adaptive planning
   */
  timeToUpdateRouting?: number;
}

export interface IStatsOperators {
  /**
   * Number of tuples produced by a given operator. Corresponds to number of matched bindings
   * the associated triple pattern
   */
  producedTuples: number;
  /**
   * Time the intermediate results queue was empty (s)
   */
  timeEmpty: number;
  /**
   * Time the intermediate results queue has atleast one entry (s)
   */
  timeNonEmpty: number;
  /**
   * Number of times a read() call produced no results
   */
  emptyReads: number;
  /**
   * Number of times a read() call produced a result (does not have to be a join result)
   */
  nonEmptyReads: number;
  /**
   * Number of tuples dropped by the authoritative source filter, i.e. tuples whose source
   * document a composite resource has claimed authority over
   */
  filteredByAuthoritativeSource: number;
  /**
   * Number of tuples pruned because every operator this composite resource covers had already
   * produced the matching part of them. Only ever nonzero on a composite resource operator
   */
  prunedAsAlreadyCovered: number;
}

/**
 * Interface denoting a given plan (or routing order) in the execution space and some statistics.
 */
export interface IPlanStatistic {
  order: number[];
  orderElements: Record<string, IOrderStatistic>;
  totalIntermediate: number;
  totalOutput: number;
}

/**
 * Interface denoting statistics of a given order signature.
 */
export interface IOrderStatistic {
  orderSignature: number[];
  in: number;
  out: number;
  selectivity: number;
}
