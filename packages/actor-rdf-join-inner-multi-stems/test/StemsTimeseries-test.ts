import { ActorHashBindingsMurmur } from '@comunica/actor-hash-bindings-murmur';
import { ActionContext, Bus } from '@comunica/core';
import type { BindingsStream, IStemsTimeseries } from '@comunica/types';
import { BindingsFactory } from '@comunica/utils-bindings-factory';
import type * as RDF from '@rdfjs/types';
import { ArrayIterator } from 'asynciterator';
import { DataFactory } from 'rdf-data-factory';
import { ActorRdfJoinMultiStems } from '../lib/ActorRdfJoinMultiStems';
import { RouterFixedMinimalIndex } from '../lib/routers/FixedRouter';
import { RouterLotterySchedulingSignature } from '../lib/routers/LotterySignatureRouter';
import { StemsControllerStream, TimestampGenerator } from '../lib/StemsControllerStream';
import { StemsOperatorStream, type HashFunction, type JoinFunction } from '../lib/StemsOperatorStream';
import { StemsTimeseries } from '../lib/StemsTimeseries';
import { computePairwiseJoinVariables } from '../lib/utils/JoinVariables';

const DF = new DataFactory();
const BF = new BindingsFactory(DF);

type Row = Record<string, string>;

const sum = (values: number[]): number => values.reduce((total, value) => total + value, 0);

/**
 * A star join over ?s with three patterns, ?s p_i ?o_i, so that every operator can follow every other and
 * the router has a choice in every state.
 */
describe('StemsTimeseries', () => {
  let hashFn: HashFunction;
  const joinFn = <JoinFunction> ActorRdfJoinMultiStems.joinBindings;
  const variables = [ 0, 1, 2 ].map(i => [ DF.variable('s'), DF.variable(`o${i}`) ]);
  const joinVariables = computePairwiseJoinVariables(variables);
  const pattern = (i: number): any => ({
    type: 'pattern',
    subject: variables[i][0],
    predicate: DF.namedNode(`http://example.org/p${i}`),
    object: variables[i][1],
    graph: DF.defaultGraph(),
  });
  const bindings = (rows: Row[]): RDF.Bindings[] => rows.map(row =>
    BF.bindings(Object.entries(row).map(([ key, val ]) => [ DF.variable(key), DF.literal(val) ])));
  // Subjects s0..s19 for every pattern, with one, two and three objects per subject
  const rows: Row[][] = [ 1, 2, 3 ].map((objects, i) => Array.from({ length: 20 }, (_, s) => s)
    .flatMap(s => Array.from({ length: objects }, (_, o) => ({ s: `s${s}`, [`o${i}`]: `${s}-${o}` }))));

  beforeAll(async() => {
    const hashActor = new ActorHashBindingsMurmur({ name: 'actor', bus: new Bus({ name: 'bus' }) });
    hashFn = (await hashActor.run({ context: new ActionContext() })).hashFunction;
  });

  function operator(index: number, mask: number, operations: any[], operatorVariables: RDF.Variable[],
    source: RDF.Bindings[]): StemsOperatorStream {
    return new StemsOperatorStream(
      <BindingsStream> <unknown> new ArrayIterator(source, { autoStart: false }),
      new TimestampGenerator(),
      hashFn,
      joinFn,
      index,
      mask,
      operations,
      operatorVariables,
      [],
      joinVariables[Math.min(index, 2)],
      false,
    );
  }

  async function run(router: RouterFixedMinimalIndex | RouterLotterySchedulingSignature, updateFrequency: number):
  Promise<{ timeseries: StemsTimeseries; operators: StemsOperatorStream[]; results: number }> {
    const timeseries = new StemsTimeseries(
      [ 0, 1, 2 ].map(i => `p${i}`),
      operations => operations.map((operation: any) => operation.predicate.value.split('/').pop()).join(' . '),
    );
    const timestamps = new TimestampGenerator();
    const operators = rows.map((relation, i) => new StemsOperatorStream(
      <BindingsStream> <unknown> new ArrayIterator(bindings(relation), { autoStart: false }),
      timestamps,
      hashFn,
      joinFn,
      i,
      1 << i,
      [ pattern(i) ],
      variables[i],
      [],
      joinVariables[i],
      false,
    ));
    const controller = new StemsControllerStream(operators, router, updateFrequency, timeseries);
    let results = 0;
    await new Promise<void>((resolve, reject) => {
      controller.on('data', () => results++);
      controller.on('end', resolve);
      controller.on('error', reject);
    });
    return { timeseries, operators, results };
  }

  function intervals(data: IStemsTimeseries): number {
    return data.t.length;
  }

  it('records every routing update, aligned and complete', async() => {
    const { timeseries, operators, results } = await run(new RouterLotterySchedulingSignature(), 10);
    const data = timeseries.data;
    const n = intervals(data);

    expect(results).toBe(20 * 1 * 2 * 3);
    // Routing updates during the join, and the end
    expect(n).toBeGreaterThan(2);
    expect(data.bindings.every((value, i) => i === 0 || value >= data.bindings[i - 1])).toBe(true);
    expect(data.operators).toEqual([ 'p0', 'p1', 'p2' ]);
    expect(data.addedAt).toEqual([ 0, 0, 0 ]);
    for (const series of [ data.bindings, data.results, data.routingMs, data.t ]) {
      expect(series).toHaveLength(n);
    }
    expect(data.routingMs.at(-1)).toBe(0);
    expect([ ...data.t ].sort((left, right) => left - right)).toEqual(data.t);

    // The intervals add up to what the join and its operators counted in total
    expect(sum(data.results)).toBe(results);
    for (const [ i, op ] of operators.entries()) {
      expect(data.arrived[i]).toHaveLength(n);
      expect(sum(data.arrived[i])).toBe(rows[i].length);
      expect(sum(data.filtered[i])).toBe(0);
      for (const [ signature, counts ] of Object.entries(op.selectivitiesSignatures)) {
        const series = data.selectivity[i][Number(signature)];
        expect(series.in).toHaveLength(n);
        expect(series.out).toHaveLength(n);
        expect(sum(series.in)).toBe(counts.in);
        expect(sum(series.out)).toBe(counts.out);
      }
    }

    // In a star every state has a choice of next operator, recorded for every interval
    expect(Object.keys(data.chosen).length).toBeGreaterThan(0);
    for (const series of Object.values(data.chosen)) {
      expect(series).toHaveLength(n);
      expect(series.every(next => next >= -1 && next <= 2)).toBe(true);
    }

    expect(timeseries.statistics.operations).toEqual([ 'p0', 'p1', 'p2' ]);
    expect(timeseries.statistics.timeseries).toBe(data);
    expect(timeseries.statistics.final?.operatorSummaries).toHaveLength(3);
  });

  it('keeps the series of every run when the routing table is updated after every tuple', async() => {
    const updatedEvery10 = (await run(new RouterFixedMinimalIndex(), 10)).timeseries.data;
    const { timeseries } = await run(new RouterFixedMinimalIndex(), 1);
    const data = timeseries.data;
    expect(intervals(data)).toBeGreaterThan(intervals(updatedEvery10) * 5);
    expect(data.bindings.at(-1)).toBe(updatedEvery10.bindings.at(-1));
    expect(sum(data.results)).toBe(120);
  });

  it('records a composite resource from the interval it was added in, with its domains', () => {
    const timeseries = new StemsTimeseries([], () => 'p');
    const base = [ 0, 1 ].map(i => operator(i, 1 << i, [ pattern(i) ], variables[i], []));
    for (const op of base) {
      timeseries.addOperator(op, false);
    }
    const state = { operators: base, routingTable: {}, bindings: 0, results: 0 };
    timeseries.endInterval(state, 1.5);
    timeseries.endInterval(state, 2);

    const composite = operator(2, 0b11, [ pattern(0), pattern(1) ], [ DF.variable('s') ], []);
    composite.coveredOperators = base;
    timeseries.addOperator(composite, true);
    timeseries.addComposite(2, 'http://example.org/a/');
    timeseries.endInterval({ ...state, operators: [ ...base, composite ]});
    timeseries.addComposite(2, 'http://example.org/b/');
    timeseries.finish({ ...state, operators: [ ...base, composite ]}, <any> { operatorSummaries: []});
    // Finishing twice does not add another interval
    expect(timeseries.finish({ ...state, operators: [ ...base, composite ]}, <any> {})).toBe(false);

    const data = timeseries.data;
    expect(data.operators).toEqual([ 'p', 'p', 'COMPOSITE p' ]);
    expect(data.addedAt).toEqual([ 0, 0, 2 ]);
    expect(data.composites).toEqual({ 2: [{ domain: 'http://example.org/a/', at: 2 }, { domain: 'http://example.org/b/', at: 3 }]});
    expect(data.routingMs).toEqual([ 1.5, 2, 0, 0 ]);
    expect(data.arrived[2]).toEqual([ 0, 0, 0, 0 ]);
    expect(data.pruned[2]).toEqual([ 0, 0, 0, 0 ]);
    expect(data.pruned[0]).toBeUndefined();
  });

  it('records no choice for a signature the routing table stops offering one for', () => {
    const timeseries = new StemsTimeseries([], () => 'p');
    const entry = (next: number): any => ({ next, operations: [], joinVars: []});
    const state = { operators: [], bindings: 0, results: 0 };
    timeseries.endInterval({ ...state, routingTable: { 1: [[ entry(2), entry(3) ]], 2: [[ entry(1) ]] }});
    timeseries.endInterval({ ...state, routingTable: { 1: [[ entry(3), entry(2) ]] }});
    timeseries.endInterval({ ...state, routingTable: {}});
    timeseries.endInterval({ ...state, routingTable: { 4: [[ entry(1), entry(2) ]] }});
    expect(timeseries.data.chosen).toEqual({ 1: [ 2, 3, -1, -1 ], 4: [ -1, -1, -1, 1 ]});
  });
});
