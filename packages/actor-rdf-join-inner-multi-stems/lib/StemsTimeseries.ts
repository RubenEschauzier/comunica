import type { IAdaptiveJoinComponentStatistics, IAdaptivePlanStatistics, IStemsTimeseries } from '@comunica/types';
import type { Algebra } from '@comunica/utils-algebra';
import type { IStemsRoutingEntry } from './routers/BaseRouter';
import type { StemsOperatorStream } from './StemsOperatorStream';

/**
 * The state of the join at the end of an interval, as the controller knows it.
 */
export interface IStemsJoinState {
  operators: StemsOperatorStream[];
  routingTable: Record<string, IStemsRoutingEntry[][]>;
  /**
   * The tuples the join has processed so far.
   */
  bindings: number;
  /**
   * The results the join has produced so far.
   */
  results: number;
}

/**
 * Records how a SteMs join routes its tuples, interval by interval (see IStemsTimeseries).
 *
 * The operators count cumulatively; this keeps the counts seen at the end of the previous interval
 * and records the difference, so that every interval holds what happened in it.
 */
export class StemsTimeseries {
  /**
   * The statistics of the component, filled in place, as they are shared with whoever reports them.
   */
  public readonly statistics: IAdaptiveJoinComponentStatistics;
  public readonly data: IStemsTimeseries;
  private readonly start = performance.now();
  private intervals = 0;
  private lastResults = 0;
  private readonly last = new Map<string, number>();
  private finished = false;

  /**
   * @param operations The join entries of the component, as SPARQL.
   * @param describe The operations of an operator as text, such as SPARQL.
   */
  public constructor(operations: string[], private readonly describe: (operations: Algebra.Operation[]) => string) {
    this.data = {
      operators: [],
      addedAt: [],
      composites: {},
      startedAt: Date.now(),
      t: [],
      bindings: [],
      results: [],
      routingMs: [],
      arrived: {},
      filtered: {},
      pruned: {},
      selectivity: {},
      chosen: {},
    };
    this.statistics = { operations, timeseries: this.data };
  }

  /**
   * Ends the last interval and adds the summary of the end of the execution, once.
   * @return If this was the first call.
   */
  public finish(state: IStemsJoinState, final: IAdaptivePlanStatistics): boolean {
    if (this.finished) {
      return false;
    }
    this.finished = true;
    this.endInterval(state);
    this.statistics.final = final;
    return true;
  }

  /**
   * Registers an operator, at the index it has in the controller, from the current interval on.
   */
  public addOperator(operator: StemsOperatorStream, composite: boolean): void {
    const description = this.describe(operator.operations);
    this.data.operators[operator.operatorIndex] = composite ? `COMPOSITE ${description}` : description;
    this.data.addedAt[operator.operatorIndex] = this.intervals;
  }

  /**
   * Registers a resource of the given domain feeding the composite resource operator at the given index.
   */
  public addComposite(operatorIndex: number, domain: string): void {
    (this.data.composites[operatorIndex] ??= []).push({ domain, at: this.intervals });
  }

  /**
   * Ends the current interval: at a routing table update, with the time it took, or at the end of the
   * execution, without one.
   */
  public endInterval(state: IStemsJoinState, routingMs = 0): void {
    const interval = this.intervals++;
    this.data.t.push(Math.round(performance.now() - this.start));
    this.data.bindings.push(state.bindings);
    this.data.results.push(state.results - this.lastResults);
    this.lastResults = state.results;
    this.data.routingMs.push(Math.round(routingMs * 1000) / 1000);

    for (const operator of state.operators) {
      const index = operator.operatorIndex;
      const filtered = operator.nFilteredByAuthoritativeSource;
      const pruned = operator.nPrunedAsAlreadyCovered;
      this.push(this.data.arrived, index, interval, this.delta(`a${index}`, operator.producedFromSource + filtered + pruned));
      this.push(this.data.filtered, index, interval, this.delta(`f${index}`, filtered));
      if (operator.isCompositeResource) {
        this.push(this.data.pruned, index, interval, this.delta(`p${index}`, pruned));
      }
      const signatures = (this.data.selectivity[index] ??= {});
      for (const [ signature, counts ] of Object.entries(operator.selectivitiesSignatures)) {
        const series = (signatures[Number(signature)] ??= { in: [], out: []});
        this.pushTo(series.in, interval, this.delta(`i${index}:${signature}`, counts.in));
        this.pushTo(series.out, interval, this.delta(`o${index}:${signature}`, counts.out));
      }
    }

    for (const [ signature, routes ] of Object.entries(state.routingTable)) {
      const candidates = routes[0];
      if (candidates && candidates.length > 1) {
        this.pushTo((this.data.chosen[Number(signature)] ??= []), interval, candidates[0].next, -1);
      }
    }
    // A signature the routing table no longer offers a choice for has none in this interval
    for (const series of Object.values(this.data.chosen)) {
      this.pushTo(series, interval + 1, -1, -1, true);
    }
  }

  /**
   * The increase of a cumulative count since the end of the previous interval.
   */
  private delta(key: string, value: number): number {
    const previous = this.last.get(key) ?? 0;
    this.last.set(key, value);
    return value - previous;
  }

  private push(series: Record<number, number[]>, index: number, interval: number, value: number): void {
    this.pushTo((series[index] ??= []), interval, value);
  }

  /**
   * Sets the value of the given interval, filling the intervals before it that have none. With
   * onlyFill, it only fills the series up to the given length.
   */
  private pushTo(series: number[], interval: number, value: number, fill = 0, onlyFill = false): void {
    while (series.length < interval) {
      series.push(fill);
    }
    if (!onlyFill) {
      series.push(value);
    }
  }
}
