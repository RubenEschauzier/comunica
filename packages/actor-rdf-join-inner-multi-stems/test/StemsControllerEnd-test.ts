import { ActorHashBindingsMurmur } from '@comunica/actor-hash-bindings-murmur';
import { ActionContext, Bus } from '@comunica/core';
import type { BindingsStream } from '@comunica/types';
import { BindingsFactory } from '@comunica/utils-bindings-factory';
import type * as RDF from '@rdfjs/types';
import { AsyncIterator } from 'asynciterator';
import { DataFactory } from 'rdf-data-factory';
import { ActorRdfJoinMultiStems } from '../lib/ActorRdfJoinMultiStems';
import { RouterFixedMinimalIndex } from '../lib/routers/FixedRouter';
import { RouterLotteryScheduling } from '../lib/routers/LotteryRouter';
import { StemsControllerStream, TimestampGenerator } from '../lib/StemsControllerStream';
import { StemsOperatorStream, type HashFunction, type JoinFunction } from '../lib/StemsOperatorStream';
import { computePairwiseJoinVariables } from '../lib/utils/JoinVariables';

const DF = new DataFactory();
const BF = new BindingsFactory(DF);

type Row = Record<string, string>;

/**
 * A source that hands out its items one at a time, each a macrotask after the previous one, and ends
 * right after its last item. Its end can therefore arrive while the controller is still routing
 * intermediate results between operators, as it does for a source that ends late, such as an OPTIONAL
 * that can only emit its unmatched rows once its right side has ended. The tests read the controller
 * like a consumer under backpressure, so a source can end in the middle of that routing.
 */
class TrickleIterator<T> extends AsyncIterator<T> {
  private readonly pending: T[];
  private available: T[] = [];

  public constructor(items: T[], startDelay: number) {
    super();
    this.pending = [ ...items ];
    setTimeout(() => this.release(), startDelay);
  }

  private release(): void {
    const next = this.pending.shift();
    if (next === undefined) {
      this.close();
      return;
    }
    this.available.push(next);
    this.readable = true;
    if (this.pending.length === 0) {
      this.close();
    } else {
      setImmediate(() => this.release());
    }
  }

  public override read(): T | null {
    const item = this.available.shift();
    if (item === undefined) {
      this.readable = false;
      return null;
    }
    return item;
  }

  public override close(): void {
    // Only ends once its items have been read, as an ArrayIterator would
    if (this.available.length === 0) {
      super.close();
    } else {
      setImmediate(() => this.close());
    }
  }
}

describe('StemsControllerStream ending', () => {
  let hashFn: HashFunction;
  const joinFn = <JoinFunction> ActorRdfJoinMultiStems.joinBindings;

  beforeAll(async() => {
    const hashActor = new ActorHashBindingsMurmur({ name: 'actor', bus: new Bus({ name: 'bus' }) });
    hashFn = (await hashActor.run({ context: new ActionContext() })).hashFunction;
  });

  function mulberry32(seed: number): () => number {
    let state = seed;
    return () => {
      // eslint-disable-next-line unicorn/prefer-math-trunc
      state = (state + 0x6D2B79F5) | 0;
      let t = Math.imul(state ^ (state >>> 15), 1 | state);
      t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  const serialize = (row: Row): string => Object.keys(row).sort().map(key => `${key}=${row[key]}`).join(';');

  // Chain query t_i = (?v_i, p_i, ?v_{i+1}), each pattern with its own rows and a source starting late or early
  function generateCase(seed: number): { rows: Row[][]; delays: number[] } {
    const random = mulberry32(seed);
    const pick = (n: number): number => Math.floor(random() * n);
    const nPatterns = 3 + pick(3);
    const rows: Row[][] = [];
    for (let i = 0; i < nPatterns; i++) {
      const relation: Row[] = [];
      for (let k = 0; k < 2 + pick(6); k++) {
        relation.push({ [`v${i}`]: `${pick(3)}`, [`v${i + 1}`]: `${pick(3)}` });
      }
      rows.push(relation);
    }
    // One pattern, the last one in most cases, arrives well after the others, in a burst
    const late = random() < 0.7 ? nPatterns - 1 : pick(nPatterns);
    const delays = rows.map((_, i) => i === late ? 20 : pick(3));
    return { rows, delays };
  }

  function expected(rows: Row[][]): string[] {
    let result: Row[] = [{}];
    for (const relation of rows) {
      result = result.flatMap(left => relation
        .filter(right => Object.keys(right).every(key => left[key] === undefined || left[key] === right[key]))
        .map(right => ({ ...left, ...right })));
    }
    return result.map(serialize).sort();
  }

  async function actual(rows: Row[][], delays: number[], router: RouterFixedMinimalIndex | RouterLotteryScheduling):
  Promise<string[]> {
    const variables = rows.map((_, i) => [ DF.variable(`v${i}`), DF.variable(`v${i + 1}`) ]);
    const joinVariables = computePairwiseJoinVariables(variables);
    const timestamps = new TimestampGenerator();
    const operators = rows.map((relation, i) => new StemsOperatorStream(
      <BindingsStream> <unknown> new TrickleIterator(
        relation.map(row => BF.bindings(Object.entries(row).map(([ key, val ]) => [ DF.variable(key), DF.literal(val) ]))),
        delays[i],
      ),
      timestamps,
      hashFn,
      joinFn,
      i,
      1 << i,
      [ <any> { type: 'pattern', subject: variables[i][0], predicate: DF.namedNode(`http://example.org/p${i}`), object: variables[i][1], graph: DF.defaultGraph() } ],
      variables[i],
      [],
      joinVariables[i],
      false,
    ));
    const controller = new StemsControllerStream(operators, router, 1);
    // Read like a consumer under backpressure: one result at a time, yielding to the event loop after
    // each, so that sources can end while the controller still holds intermediate results
    const results: string[] = [];
    let error: Error | undefined;
    controller.on('error', (cause: Error) => {
      error = cause;
    });
    while (!controller.done && !error) {
      const binding = <RDF.Bindings | null> controller.read();
      if (binding === null) {
        await new Promise<void>(resolve => setTimeout(resolve, 1));
        continue;
      }
      const row: Row = {};
      for (const [ key, val ] of binding) {
        row[key.value] = val.value;
      }
      results.push(serialize(row));
      await new Promise<void>(resolve => setImmediate(resolve));
    }
    if (error) {
      throw error;
    }
    return results.sort();
  }

  it.each([
    [ 'fixed', () => new RouterFixedMinimalIndex() ],
    [ 'lottery', () => new RouterLotteryScheduling() ],
  ])('produces every result when a source ends while results are still routed (%s router)', async(_, createRouter) => {
    const failures: string[] = [];
    for (let seed = 1; seed <= 150; seed++) {
      const { rows, delays } = generateCase(seed);
      const want = expected(rows);
      const got = await actual(rows, delays, createRouter());
      if (got.join('\n') !== want.join('\n')) {
        failures.push(`seed ${seed}: expected ${want.length}, got ${got.length}`);
      }
    }
    expect(failures).toEqual([]);
  });

  it('ends without being read once every source has ended and nothing is left', async() => {
    const variables = [ 0, 1, 2 ].map(i => [ DF.variable(`v${i}`), DF.variable(`v${i + 1}`) ]);
    const joinVariables = computePairwiseJoinVariables(variables);
    const rows: Row[] = [{ v0: 'a', v1: 'b' }, { v1: 'b', v2: 'c' }, { v2: 'c', v3: 'd' }];
    const sources = rows.map(row => new TrickleIterator(
      [ BF.bindings(Object.entries(row).map(([ key, val ]) => [ DF.variable(key), DF.literal(val) ])) ],
      0,
    ));
    const timestamps = new TimestampGenerator();
    const operators = sources.map((source, i) => new StemsOperatorStream(
      <BindingsStream> <unknown> source,
      timestamps,
      hashFn,
      joinFn,
      i,
      1 << i,
      [ <any> { type: 'pattern', subject: variables[i][0], predicate: DF.namedNode(`http://example.org/p${i}`), object: variables[i][1], graph: DF.defaultGraph() } ],
      variables[i],
      [],
      joinVariables[i],
      false,
    ));
    const controller = new StemsControllerStream(operators, new RouterFixedMinimalIndex(), 1);
    const ended = new Promise<void>(resolve => controller.on('end', resolve));

    // Read until the result, then stop reading altogether
    let result: RDF.Bindings | null = null;
    while (result === null) {
      result = <RDF.Bindings | null> controller.read();
      if (result === null) {
        await new Promise<void>(resolve => setTimeout(resolve, 1));
      }
    }
    expect(result.get('v3')?.value).toBe('d');

    await expect(Promise.race([
      ended.then(() => 'ended'),
      new Promise(resolve => setTimeout(() => resolve('still open'), 200)),
    ])).resolves.toBe('ended');
    expect(controller.done).toBe(true);
  });
});
