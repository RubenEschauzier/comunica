import { ActorHashBindingsMurmur } from '@comunica/actor-hash-bindings-murmur';
import { ActionContext, Bus } from '@comunica/core';
import type { BindingsStream } from '@comunica/types';
import { BindingsFactory } from '@comunica/utils-bindings-factory';
import type * as RDF from '@rdfjs/types';
import { ArrayIterator, TransformIterator, UnionIterator } from 'asynciterator';
import type { AsyncIterator } from 'asynciterator';
import { DataFactory } from 'rdf-data-factory';
import { ActorRdfJoinMultiStems } from '../lib/ActorRdfJoinMultiStems';
import type { IStemsRouter } from '../lib/routers/BaseRouter';
import { RouterFixedMinimalIndex } from '../lib/routers/FixedRouter';
import { RouterLotteryScheduling } from '../lib/routers/LotteryRouter';
import { StemsControllerStream, TimestampGenerator } from '../lib/StemsControllerStream';
import { StemsOperatorStream, type HashFunction, type JoinFunction } from '../lib/StemsOperatorStream';
import { computePairwiseJoinVariables, hasCartesianProduct } from '../lib/utils/JoinVariables';

const DF = new DataFactory();
const BF = new BindingsFactory(DF);

type Row = Record<string, string>;

/**
 * A source giving some tuples right away and the rest once released, so base tuples can be stored before a
 * composite resource and its claim are registered, as happens when a pod's documents arrive before its
 * composite resource answers. A union over two parts, like the sources of a composite resource operator.
 */
function deferredSource<T>(early: T[], late: T[]): { iterator: AsyncIterator<T>; release: () => void } {
  let release!: () => void;
  const released = new Promise<AsyncIterator<T>>((resolve) => {
    release = () => resolve(new ArrayIterator(late, { autoStart: false }));
  });
  const iterator = new UnionIterator<T>([
    new ArrayIterator(early, { autoStart: false }),
    new TransformIterator<T>(released, { autoStart: false }),
  ], { autoStart: false });
  return { iterator, release };
}

/**
 * Exactness with claims: base operators hold all data, composite resources hold the join of their block
 * within the domains they claim, and the base operators drop what falls in those domains once the claim
 * is registered. Whichever way the composite resources are used, the result has to be the plain join of
 * the base data, each solution once.
 */
describe('SteMs routing with claimed composite resources', () => {
  let hashFn: HashFunction;
  const joinFn = <JoinFunction> ActorRdfJoinMultiStems.joinBindings;
  const flags = {
    virtual: StemsControllerStream.VIRTUAL_COMPOSITES,
    claim: StemsControllerStream.CLAIM_DIRECTED_ROUTING,
  };

  beforeAll(async() => {
    const hashActor = new ActorHashBindingsMurmur({ name: 'actor', bus: new Bus({ name: 'bus' }) });
    hashFn = (await hashActor.run({ context: new ActionContext() })).hashFunction;
  });

  afterAll(() => {
    StemsControllerStream.VIRTUAL_COMPOSITES = flags.virtual;
    StemsControllerStream.CLAIM_DIRECTED_ROUTING = flags.claim;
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

  const POD = (pod: number): string => `http://pod${pod}/`;

  interface IComposite {
    patterns: number[];
    domains: number[];
    // The rows of each request: one for a whole request, one per batch of values for a bound one
    batches: Row[][];
    // For a bound composite, the variable and the values each batch is sent with
    bound?: { variable: string; values: string[][] };
    // The rows of the block requested whole
    rows: Row[];
  }

  interface ICase {
    // Per pattern its subject and object variable
    patterns: [string, string][];
    base: Row[][];
    composites: IComposite[];
    // Per base pattern, how many of its rows are stored before the composite resources are registered
    early: number[];
    // Per composite resource and request, after how many ticks it is registered (ascending per composite)
    delay: number[][];
    // Whether every pattern also has a constant subject in common, through which the join connects parts
    // sharing no variable, as with the patterns of a star around a constant
    hub: boolean;
  }

  const SHAPES: { patterns: [string, string][]; blocks: number[][] }[] = [
    // Chain a-b-c-d-e
    {
      patterns: [[ 'a', 'b' ], [ 'b', 'c' ], [ 'c', 'd' ], [ 'd', 'e' ]],
      blocks: [[ 0 ], [ 1 ], [ 0, 1 ], [ 1, 2 ], [ 2, 3 ], [ 1, 2, 3 ]],
    },
    // A star on b inside a chain: a-b, b-c, b-d, d-e
    {
      patterns: [[ 'a', 'b' ], [ 'b', 'c' ], [ 'b', 'd' ], [ 'd', 'e' ]],
      blocks: [[ 1, 2 ], [ 3 ], [ 0 ], [ 0, 1 ], [ 2, 3 ]],
    },
  ];
  // Parts sharing no variable, joined as a cartesian product through a constant subject they have in common (see
  // ICase#hub), as the parts of a star around a constant are (FedShop q02, q12): a composite resource over one
  // part shares no variable with the other
  const CARTESIAN_SHAPES: { patterns: [string, string][]; blocks: number[][] }[] = [
    // Two chains a-b-c and d-e-f
    {
      patterns: [[ 'a', 'b' ], [ 'b', 'c' ], [ 'd', 'e' ], [ 'e', 'f' ]],
      blocks: [[ 0, 1 ], [ 2, 3 ], [ 0 ], [ 3 ]],
    },
    // A star on a, and two patterns sharing nothing with it or each other
    {
      patterns: [[ 'a', 'b' ], [ 'a', 'c' ], [ 'd', 'e' ], [ 'f', 'g' ]],
      blocks: [[ 0, 1 ], [ 2 ], [ 3 ]],
    },
  ];
  // The same star, also together with the hop hanging off d (an extended block, see forward)
  const NESTED_SHAPES = [
    SHAPES[0],
    { patterns: SHAPES[1].patterns, blocks: [[ 1, 2 ], [ 1, 2, 3 ], [ 0, 1 ], [ 3 ], [ 0 ]]},
  ];

  /**
   * Whether the large block is the small one extended forward: its other patterns all have as subject an object
   * variable of the small block that is no subject in it, a hop hanging off it as extended blocks take it in.
   * Such a hop's triples are in the pod of its subject, so the large block is complete within the pod for the
   * rows of the small one it extends.
   */
  function forward(patterns: [string, string][], small: number[], large: number[]): boolean {
    if (large.length <= small.length || !small.every(p => large.includes(p))) {
      return false;
    }
    const subjects = new Set(small.map(p => patterns[p][0]));
    const objects = new Set(small.map(p => patterns[p][1]));
    return large.filter(p => !small.includes(p))
      .every(p => objects.has(patterns[p][0]) && !subjects.has(patterns[p][0]));
  }

  function join(relations: Row[][]): Row[] {
    let result: Row[] = [{}];
    for (const relation of relations) {
      const next: Row[] = [];
      for (const left of result) {
        for (const right of relation) {
          if (Object.keys(right).every(key => left[key] === undefined || left[key] === right[key])) {
            next.push({ ...left, ...right });
          }
        }
      }
      result = next;
    }
    return result;
  }

  /**
   * With anchorComplete, only blocks every pattern of which binds all of the block's anchors (stars and
   * single patterns). Otherwise chains as well, in which some patterns bind only part of the anchors, so
   * that their tuples cannot be dropped when stored and the split between the routes has to be decided on
   * the whole solution of the block.
   * With nested, a block and its forward extension may share a pod, as a star and the star with its hop are
   * sent together (one OPTIONAL request, or two requests): both whole, the star holding only the rows the
   * extension does not extend.
   */
  function generateCase(
    seed: number,
    anchorComplete: boolean,
    boundRequests = false,
    nested = false,
    cartesian = false,
  ): ICase {
    const random = mulberry32(seed);
    const pick = (n: number): number => Math.floor(random() * n);
    const shapes = cartesian ? CARTESIAN_SHAPES : nested ? NESTED_SHAPES : SHAPES;
    const shape = shapes[pick(shapes.length)];
    const value = (): string => `${POD(pick(3))}e${pick(2)}`;
    const base = shape.patterns.map(([ s, o ]) => {
      const rows = new Map<string, Row>();
      for (let k = 0; k < 2 + pick(4); k++) {
        const row = { [s]: value(), [o]: value() };
        rows.set(`${row[s]} ${row[o]}`, row);
      }
      return [ ...rows.values() ];
    });

    // Composite resources over distinct blocks; those sharing a pattern claim disjoint domains, as a pod
    // partitions the query into disjoint blocks
    const composites: IComposite[] = [];
    const blocks = shape.blocks
      .filter(block => !anchorComplete || block.every(p => block.every(q =>
        shape.patterns[p].includes(shape.patterns[q][0]))))
      .sort(() => random() - 0.5)
      .slice(0, 1 + pick(3));
    for (const patterns of blocks) {
      const sharesPod = (other: IComposite): boolean => nested &&
        (forward(shape.patterns, other.patterns, patterns) || forward(shape.patterns, patterns, other.patterns));
      const taken = new Set(composites
        .filter(other => other.patterns.some(p => patterns.includes(p)) && !sharesPod(other))
        .flatMap(other => other.domains));
      const free = [ 0, 1 ].filter(pod => !taken.has(pod));
      if (free.length === 0) {
        continue;
      }
      const domains = free.filter(() => random() < 0.7);
      if (domains.length === 0) {
        domains.push(free[0]);
      }
      const anchors = [ ...new Set(patterns.map(p => shape.patterns[p][0])) ];
      const blockRows = join(patterns.map(p => base[p]));
      const rows = blockRows
        .filter(row => domains.some(pod => anchors.every(anchor => row[anchor].startsWith(POD(pod)))));
      // A bound composite is asked for its block in batches of values of a variable that is no anchor, and
      // some values are never sent at all
      const candidates = [ ...new Set(patterns.map(p => shape.patterns[p][1])) ].filter(name => !anchors.includes(name));
      if (boundRequests && candidates.length > 0 && random() < 0.7) {
        const variable = candidates[pick(candidates.length)];
        const values = [ ...new Set(blockRows.map(row => row[variable])) ]
          .sort(() => random() - 0.5)
          .filter(() => random() < 0.8);
        const nBatches = 1 + pick(3);
        const batchValues: string[][] = Array.from({ length: nBatches }, () => []);
        for (const value of values) {
          batchValues[pick(nBatches)].push(value);
        }
        composites.push({
          patterns,
          domains,
          batches: batchValues.map(batch => rows.filter(row => batch.includes(row[variable]))),
          bound: { variable, values: batchValues },
          rows,
        });
      } else {
        composites.push({ patterns, domains, batches: [ rows ], rows });
      }
    }

    const sharing = (small: IComposite, large: IComposite): boolean =>
      forward(shape.patterns, small.patterns, large.patterns) && small.domains.some(pod => large.domains.includes(pod));
    // A bound extended block is sent on its own, so a block and its extension sharing a pod are both whole
    for (const small of composites) {
      for (const large of composites.filter(other => sharing(small, other))) {
        for (const composite of [ small, large ]) {
          composite.batches = [ composite.rows ];
          delete composite.bound;
        }
      }
    }
    // The star holds only the rows its extension does not extend: those whose hop is missing or leaves the pod
    const key = (patterns: number[], row: Row): string =>
      [ ...new Set(patterns.flatMap(p => shape.patterns[p])) ].sort().map(name => `${name}=${row[name]}`).join(';');
    for (const small of composites) {
      for (const large of composites.filter(other => sharing(small, other))) {
        const extended = new Set(large.rows.map(row => key(small.patterns, row)));
        small.batches = small.batches.map(batch => batch.filter(row => !extended.has(key(small.patterns, row))));
      }
    }

    return {
      patterns: shape.patterns,
      base,
      composites,
      early: base.map(rows => pick(rows.length + 1)),
      delay: composites.map(composite => composite.batches.map(() => pick(4)).sort((a, b) => a - b)),
      hub: cartesian,
    };
  }

  const serialize = (row: Row): string => Object.keys(row).sort().map(key => `${key}=${row[key]}`).join(';');

  // Copies claim-directed routing did not make, over all cases run
  let decisions = 0;

  async function actualResults(testCase: ICase, router: IStemsRouter): Promise<string[]> {
    const toBindings = (row: Row): RDF.Bindings =>
      BF.bindings(Object.entries(row).map(([ key, val ]) => [ DF.variable(key), DF.namedNode(val) ]));
    const pattern = (i: number): any => ({
      type: 'pattern',
      subject: DF.variable(testCase.patterns[i][0]),
      predicate: DF.namedNode(`http://example.org/p${i}`),
      object: DF.variable(testCase.patterns[i][1]),
      graph: DF.defaultGraph(),
    });
    const variablesOf = (patterns: number[]): RDF.Variable[] =>
      [ ...new Set(patterns.flatMap(p => testCase.patterns[p])) ].map(name => DF.variable(name));

    const baseVariables = testCase.patterns.map((_, i) => variablesOf([ i ]));
    const compositeVariables = testCase.composites.map(composite => variablesOf(composite.patterns));
    const joinVariables = computePairwiseJoinVariables([ ...baseVariables, ...compositeVariables ]);
    // As ActorRdfJoinMultiStems and StemsAdaptiveJoinComponent decide it: every operator of a component with a
    // cartesian product keeps its tuples for probes sharing no variable with it
    const hasCartesian = hasCartesianProduct(baseVariables);
    const namedNodes = testCase.hub ? [ DF.namedNode('http://example.org/hub') ] : [];

    const timestamps = new TimestampGenerator();
    const baseSources = testCase.base.map((rows, i) => deferredSource(
      rows.slice(0, testCase.early[i]).map(toBindings),
      rows.slice(testCase.early[i]).map(toBindings),
    ));
    const operators = testCase.base.map((_, i) => new StemsOperatorStream(
      <BindingsStream> <unknown> baseSources[i].iterator,
      timestamps,
      hashFn,
      joinFn,
      i,
      1 << i,
      [ pattern(i) ],
      baseVariables[i],
      namedNodes,
      joinVariables[i],
      hasCartesian,
    ));
    const controller = new StemsControllerStream(operators, router, 1);

    const results: string[] = [];
    const ended = new Promise<void>((resolve, reject) => {
      controller.on('data', (binding: RDF.Bindings) => {
        const row: Row = {};
        for (const [ key, val ] of binding) {
          row[key.value] = val.value;
        }
        results.push(serialize(row));
      });
      controller.on('end', resolve);
      controller.on('error', reject);
    });

    const tick = (): Promise<void> => new Promise(resolve => setImmediate(resolve));
    // Every request of every composite, in the order they are registered
    const order = testCase.composites
      .flatMap((composite, c) => composite.batches.map((_, b) => ({ c, b, at: testCase.delay[c][b] })))
      .sort((left, right) => left.at - right.at || left.b - right.b);
    const compositeOperators = new Map<number, StemsOperatorStream>();
    const releases = new Map<number, ((rows: Row[]) => void)[]>();
    let ticks = 0;
    for (const { c, b, at } of order) {
      for (; ticks < at; ticks++) {
        await tick();
      }
      const composite = testCase.composites[c];
      const anchors = [ ...new Set(composite.patterns.map(p => testCase.patterns[p][0])) ]
        .map(name => DF.variable(name));
      const metadata = (pod: number): Record<string, any> => ({
        authoritativeDomain: POD(pod),
        anchorTerms: anchors,
        operationToOperatorIndex: composite.patterns,
        ...composite.bound ? {
          boundVariable: DF.variable(composite.bound.variable),
          boundValues: composite.bound.values[b].map(value => DF.namedNode(value)),
        } : {},
      });
      const existing = compositeOperators.get(c);
      if (existing) {
        for (const pod of composite.domains) {
          controller.addDelegatedBlock(existing, metadata(pod));
        }
        releases.get(c)![b](composite.batches[b]);
        continue;
      }
      // One source per composite, with a part per request that is released once the request is registered
      const parts = composite.batches.map(() => {
        let release!: (rows: Row[]) => void;
        const released = new Promise<AsyncIterator<RDF.Bindings>>((resolve) => {
          release = rows => resolve(new ArrayIterator(rows.map(toBindings), { autoStart: false }));
        });
        return { release, iterator: new TransformIterator<RDF.Bindings>(released, { autoStart: false }) };
      });
      releases.set(c, parts.map(part => part.release));
      const source = new UnionIterator<RDF.Bindings>(parts.map(part => part.iterator), { autoStart: false });
      const operator = new StemsOperatorStream(
        <BindingsStream> <unknown> source,
        timestamps,
        hashFn,
        joinFn,
        // An operator's index is its position, so composite resources are numbered as they are registered
        controller.numOperators,
        composite.patterns.reduce((mask, p) => mask | (1 << p), 0),
        composite.patterns.map(pattern),
        compositeVariables[c],
        namedNodes,
        joinVariables[testCase.patterns.length + c],
        hasCartesian,
      );
      compositeOperators.set(c, operator);
      controller.addOperator(operator, metadata(composite.domains[0]));
      for (const pod of composite.domains.slice(1)) {
        controller.addDelegatedBlock(operator, metadata(pod));
      }
      releases.get(c)![b](composite.batches[b]);
    }
    // A bound composite whose requests are all registered ends once its last part is read
    for (const [ c, parts ] of releases) {
      for (const [ b, release ] of parts.entries()) {
        if (!order.some(entry => entry.c === c && entry.b === b)) {
          release([]);
        }
      }
    }
    for (const source of baseSources) {
      source.release();
    }

    await ended;
    decisions += controller.nClaimSkippedBase + controller.nClaimSkippedComposite + controller.nClaimDroppedDeclined;
    return results.sort();
  }

  const modes: [string, boolean, boolean][] = [
    [ 'routed', false, false ],
    [ 'routed, claim-directed', false, true ],
    [ 'virtual', true, false ],
  ];
  const routers: [string, () => IStemsRouter][] = [
    [ 'fixed', () => new RouterFixedMinimalIndex() ],
    [ 'lottery', () => new RouterLotteryScheduling() ],
  ];
  const seeds = process.env.CLAIM_SEEDS ?
    process.env.CLAIM_SEEDS.split(',').map(Number) :
    Array.from({ length: 300 }, (_, i) => i + 1);

  async function runWithTimeout(testCase: ICase, router: IStemsRouter): Promise<string[] | undefined> {
    return Promise.race([
      actualResults(testCase, router),
      new Promise<undefined>(resolve => setTimeout(() => resolve(undefined), 1_000)),
    ]);
  }

  function setMode(virtual: boolean, claim: boolean): void {
    StemsControllerStream.VIRTUAL_COMPOSITES = virtual;
    StemsControllerStream.CLAIM_DIRECTED_ROUTING = claim;
  }

  describe.each(modes)('%s', (_, virtual, claim) => {
    beforeEach(() => {
      setMode(virtual, claim);
      decisions = 0;
    });

    type Variant = [string, string, () => IStemsRouter, boolean, boolean, boolean, boolean];
    it.each(routers.flatMap(([ name, createRouter ]): Variant[] => [
      [ 'stars', name, createRouter, true, false, false, false ],
      [ 'chains', name, createRouter, false, false, false, false ],
      [ 'bound requests', name, createRouter, false, true, false, false ],
      [ 'blocks sent together with their extension', name, createRouter, false, true, true, false ],
      [ 'parts joined as a cartesian product', name, createRouter, false, false, false, true ],
      [ 'parts joined as a cartesian product, with bound requests', name, createRouter, false, true, false, true ],
    ]))('produces the plain join exactly once for %s (%s router)', async(
      _shapes,
      __,
      createRouter,
      anchorComplete,
      bound,
      nested,
      cartesian,
    ) => {
      const failures: string[] = [];
      for (const seed of seeds) {
        const testCase = generateCase(seed, anchorComplete, bound, nested, cartesian);
        const expected = join(testCase.base).map(serialize).sort();
        const actual = await runWithTimeout(testCase, createRouter());
        if (actual === undefined) {
          failures.push(`seed ${seed}: does not end`);
        } else if (actual.join('\n') !== expected.join('\n')) {
          const missing = expected.filter(row => !actual.includes(row)).length;
          failures.push(`seed ${seed}: expected ${expected.length}, got ${actual.length} (${missing} missing)`);
        }
      }
      expect(failures).toEqual([]);
      // The cases exercise claim-directed routing, rather than passing without it deciding anything. Cases
      // with bound requests decide only for their whole requests, so they are not counted on to do so
      if (!bound) {
        expect(decisions > 0).toBe(claim);
      }
    });
  });
});
