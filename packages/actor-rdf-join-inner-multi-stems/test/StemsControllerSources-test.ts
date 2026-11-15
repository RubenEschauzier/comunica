import { ActorHashBindingsMurmur } from '@comunica/actor-hash-bindings-murmur';
import { ActionContext, Bus } from '@comunica/core';
import type { BindingsStream } from '@comunica/types';
import { BindingsFactory } from '@comunica/utils-bindings-factory';
import type * as RDF from '@rdfjs/types';
import { AsyncIterator } from 'asynciterator';
import { DataFactory } from 'rdf-data-factory';
import { ActorRdfJoinMultiStems } from '../lib/ActorRdfJoinMultiStems';
import { RouterFixedMinimalIndex } from '../lib/routers/FixedRouter';
import { StemsControllerStream, TimestampGenerator } from '../lib/StemsControllerStream';
import { StemsOperatorStream, type HashFunction, type JoinFunction } from '../lib/StemsOperatorStream';
import { computePairwiseJoinVariables } from '../lib/utils/JoinVariables';

const DF = new DataFactory();
const BF = new BindingsFactory(DF);

/**
 * A source the test feeds by hand, and closes, destroys or fails when it wants.
 */
class ManualIterator extends AsyncIterator<RDF.Bindings> {
  private readonly items: RDF.Bindings[] = [];

  public add(row: Record<string, string>): void {
    this.items.push(BF.bindings(Object.entries(row).map(([ key, val ]) => [ DF.variable(key), DF.literal(val) ])));
    this.readable = true;
  }

  public override read(): RDF.Bindings | null {
    const item = this.items.shift();
    if (item === undefined) {
      this.readable = false;
      return null;
    }
    return item;
  }
}

const settle = (ms = 20): Promise<void> => new Promise(resolve => setTimeout(resolve, ms));

/**
 * How the controller behaves when the sources of its operators end, are destroyed by someone else, or fail.
 * A join over the chain ?v0 p0 ?v1 . ?v1 p1 ?v2 . ?v2 p2 ?v3, each pattern with one row.
 */
describe('StemsControllerStream with sources that stop', () => {
  let hashFn: HashFunction;
  const joinFn = <JoinFunction> ActorRdfJoinMultiStems.joinBindings;
  let sources: ManualIterator[];
  let controller: StemsControllerStream;
  let results: RDF.Bindings[];
  let errors: Error[];
  let ended: boolean;

  beforeAll(async() => {
    const hashActor = new ActorHashBindingsMurmur({ name: 'actor', bus: new Bus({ name: 'bus' }) });
    hashFn = (await hashActor.run({ context: new ActionContext() })).hashFunction;
  });

  beforeEach(async() => {
    const variables = [ 0, 1, 2 ].map(i => [ DF.variable(`v${i}`), DF.variable(`v${i + 1}`) ]);
    const joinVariables = computePairwiseJoinVariables(variables);
    sources = variables.map(() => new ManualIterator());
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
    controller = new StemsControllerStream(operators, new RouterFixedMinimalIndex(), 1);
    results = [];
    errors = [];
    ended = false;
    controller.on('data', (binding: RDF.Bindings) => results.push(binding));
    controller.on('error', (error: Error) => errors.push(error));
    controller.on('end', () => {
      ended = true;
    });
    sources[0].add({ v0: 'a', v1: 'b' });
    sources[1].add({ v1: 'b', v2: 'c' });
    sources[2].add({ v2: 'c', v3: 'd' });
    await settle();
  });

  it('ends once every source has ended', async() => {
    for (const source of sources) {
      source.close();
    }
    await settle();
    expect(results).toHaveLength(1);
    expect(errors).toEqual([]);
    expect(ended).toBe(true);
  });

  it('ends once a source is destroyed by another caller, keeping what it produced', async() => {
    sources[0].close();
    sources[1].close();
    // A source destroyed without a cause emits neither end nor error
    sources[2].destroy();
    await settle();
    expect(results).toHaveLength(1);
    expect(errors).toEqual([]);
    expect(ended).toBe(true);
    expect(controller.done).toBe(true);
  });

  it('keeps waiting for the other sources after one is destroyed, and ends once they have ended', async() => {
    sources[2].destroy();
    await settle();
    expect(ended).toBe(false);
    sources[0].close();
    sources[1].close();
    await settle();
    expect(ended).toBe(true);
  });

  it('passes the error of a failing source on to its consumer', async() => {
    sources[0].close();
    sources[1].close();
    expect(() => sources[2].destroy(new Error('source failed'))).not.toThrow();
    await settle();
    expect(errors.map(error => error.message)).toEqual([ 'source failed' ]);
    expect(controller.done).toBe(true);
    // The other operators no longer read from their sources
    expect(sources.every(source => source.done)).toBe(true);
  });
});
