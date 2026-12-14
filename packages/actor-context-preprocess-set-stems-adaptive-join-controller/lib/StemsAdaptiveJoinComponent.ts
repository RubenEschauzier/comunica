import { AsyncIterator, UnionIterator } from 'asynciterator';
import { AsyncReiterableArray } from 'asyncreiterable';
import type * as RDF from '@rdfjs/types';
import type { Bindings, IJoinEntryWithMetadata } from '@comunica/types';
import { Algebra, algebraUtils } from '@comunica/utils-algebra';
import { IStemsRouter, ITimestampGenerator, JoinFunction, StemsControllerStream, StemsOperatorStream, computePairwiseJoinVariables, hasCartesianProduct, indexesToMask, operationsEqual } from '@comunica/actor-rdf-join-inner-multi-stems';
import { HashFunction } from '@comunica/bus-hash-bindings';
import { IAdaptiveJoinComponent } from './IAdaptiveJoinController';

/**
 * Wrapping class for managing stems executions and dynamically adding composite sources to
 * stems execution streams.
 */
export class StemsAdaptiveJoinComponent implements IAdaptiveJoinComponent {
  public readonly id: number | string;
  public readonly operations: Algebra.Operation[];
  public readonly stemsControllerStream: StemsControllerStream;
  public readonly router: IStemsRouter;
  protected readonly joinEntries: IJoinEntryWithMetadata[];
  protected readonly timestampGenerator: ITimestampGenerator;
  protected readonly hashFn: HashFunction;
  protected readonly joinFn: JoinFunction;
  protected readonly dataFactory: RDF.DataFactory;
  protected readonly metadata?: Record<string, any>;
  /**
   * Whether the component joins entries that share no variable with any other entry (a cartesian product),
   * in which case every operator, composite resources included, keeps its tuples for probes sharing no variable
   * with it (see StemsOperatorStream#canBeCartesian).
   */
  protected readonly hasCartesian: boolean;
  protected readonly compositeSources: Map<number, AsyncReiterableArray<AsyncIterator<Bindings>>> = new Map();
  /**
   * The operator reading each entry of compositeSources, by the same mask.
   */
  protected readonly compositeOperators: Map<number, StemsOperatorStream> = new Map();
  protected finalized = false;

  public constructor(args: IAdaptiveJoinComponentSteMsArgs) {
    this.id = args.id;
    this.joinEntries = args.joinEntries;
    this.operations = args.joinEntries.map(entry => entry.operation);
    this.stemsControllerStream = args.stemsControllerStream;
    this.router = args.router;
    this.timestampGenerator = args.timestampGenerator;
    this.hashFn = args.hashFn;
    this.joinFn = args.joinFn;
    this.dataFactory = args.dataFactory;
    this.metadata = args.metadata;
    this.hasCartesian = args.hasCartesian ?? hasCartesianProduct(
      args.joinEntries.map(entry => entry.metadata.variables.map(variable => variable.variable)),
    );
  }

  public get ended(): boolean {
    return this.stemsControllerStream.ended;
  }

  public finalize(): void {
    this.finalized = true;
    for (const sourcesArray of this.compositeSources.values()) {
      if (!sourcesArray.isEnded()) {
        sourcesArray.push(null);
      }
    }
  }

  public canCoverOperations(operations: Algebra.Operation[]): boolean {
    return operations.every(targetOp =>
      this.operations.some(op => this.operationsEqual(op, targetOp))
    );
  }

  /**
   * Whether two operations are the same, compared structurally: the algebra objects handed to a
   * component are not reference-identical to the ones its join entries were built from.
   */
  public operationsEqual(left: Algebra.Operation, right: Algebra.Operation): boolean {
    return operationsEqual(left, right);
  }

  public addCompositeSource(
    operations: Algebra.Operation[],
    dataStream: AsyncIterator<Bindings>,
    metadata?: Record<string, any>,
  ): boolean {
    if (this.ended || this.finalized) {
      return false;
    }

    // Map each operation answered by this source to the index of the component operation
    // it covers (-1 when the component does not contain it). The operations are compared
    // structurally, as the algebra objects handed to us are not reference-identical to the
    // ones the join entries were built from.
    const operationToOperatorIndex = operations.map(targetOp =>
      this.operations.findIndex(op => this.operationsEqual(op, targetOp)));

    // Calculate bitmask for the operations answered by this source
    const matchedIndexes = [ ...new Set(operationToOperatorIndex.filter(idx => idx !== -1)) ].sort();

    if (matchedIndexes.length === 0) {
      return false;
    }

    // Convert to binary representation
    const setBitsMask = indexesToMask(matchedIndexes);

    // If an operator for this operation array already exists, push to its stream
    const existingSource = this.compositeSources.get(setBitsMask);
    if (existingSource) {
      if (!existingSource.isEnded()) {
        // This resource is usually authoritative for another domain than the one the operator was
        // created for, so the operators it replaces have to drop that domain as well. Without it
        // they keep producing what this resource also produces, duplicating results
        this.stemsControllerStream.addDelegatedBlock(this.compositeOperators.get(setBitsMask)!, {
          ...metadata,
          operationToOperatorIndex,
        });
        existingSource.push(dataStream);
        return true;
      }
      return false;
    }

    // Identify variables required by the component for joining with the rest of the graph
    const componentJoinVariables = this.computeJoinVariablesForSubset(matchedIndexes);
    const operatorVariables = this.extractVariablesFromOperations(operations);
    const operatorNamedNodes = this.extractSubjectNamedNodesFromOperations(operations);

    // Create dynamic source holder using AsyncReiterableArray and union iterator
    const sourcesArray = AsyncReiterableArray.fromInitialEmpty<AsyncIterator<Bindings>>();
    sourcesArray.push(dataStream);
    const unionStream = new UnionIterator(sourcesArray.iterator(), { autoStart: false });
    this.compositeSources.set(setBitsMask, sourcesArray);

    // Instantiate a new StemsOperatorStream with the component's internal generators
    const newOperatorIndex = this.stemsControllerStream.numOperators;

    const operator = new StemsOperatorStream(
      unionStream,
      this.timestampGenerator,
      this.hashFn,
      this.joinFn,
      newOperatorIndex,
      setBitsMask,
      operations,
      operatorVariables,
      operatorNamedNodes,
      componentJoinVariables,
      // In a component with a cartesian product, a probe can reach an operator this resource is attached to
      // without binding any of its variables, such as the parts of a star joined only through a constant
      // subject. Without its tuples kept for such probes, a tuple stored after the resource's tuple would never
      // join it, and with the base tuples the resource claims dropped, the solution would be lost
      this.hasCartesian,
    );

    // Attach the operator to the StemsControllerStream and recalculate routes.
    // The passed metadata contains mappings from operators to their extraction variables,
    // extended with the operator indexes covered by this source so the controller does not
    // have to rediscover them from the algebra.
    this.compositeOperators.set(setBitsMask, operator);
    this.stemsControllerStream.addOperator(operator, {
      ...metadata,
      operationToOperatorIndex,
    });

    return true;
  }

  /**
   * Determines overlapping join variables between this composite source
   * and all other existing operators in the connected component.
   * The RDF.Variable[][] indicates
   * (inner): an array of variables it can join on (multiple variables can join same time)
   * (outer): The different join variables for the other entries
   * Outer array order does not matter, just indicates which variables need to be hashed.
   *
   * This reuses the same pairwise-intersection logic ActorRdfJoinMultiStems#getJoinVariables
   * uses for base operators: the covered entries are merged into a single variable set
   * representing the composite resource, which is then compared against every entry it does
   * not cover, exactly as if the composite resource were one join entry among the rest.
   */
  protected computeJoinVariablesForSubset(matchedIndexes: number[]): RDF.Variable[][] {
    const matchedSet = new Set(matchedIndexes);
    const compositeVariables = new Map<string, RDF.Variable>();
    const uncoveredVariableSets: RDF.Variable[][] = [];

    for (let i = 0; i < this.joinEntries.length; i++) {
      const entryVariables = this.joinEntries[i].metadata.variables.map(x => x.variable);
      if (matchedSet.has(i)) {
        for (const variable of entryVariables) {
          compositeVariables.set(variable.value, variable);
        }
      } else {
        uncoveredVariableSets.push(entryVariables);
      }
    }

    // The composite resource is placed at index 0, so its row in the result is exactly its
    // intersection with every uncovered entry, which are the only other participants
    const [ compositeJoinVariables ] = computePairwiseJoinVariables(
      [ [ ...compositeVariables.values() ], ...uncoveredVariableSets ],
    );
    return compositeJoinVariables;
  }

  protected extractVariablesFromOperations(operations: Algebra.Operation[]): RDF.Variable[] {
    const vars = new Map<string, RDF.Variable>();
    for (const op of operations) {
      algebraUtils.visitOperation(op, {
        [Algebra.Types.PATTERN]: {
          visitor: (pattern) => {
            const terms = [pattern.subject, pattern.predicate, pattern.object, pattern.graph];
            for (const term of terms) {
              if (term.termType === 'Variable') {
                vars.set(term.value, term);
              }
            }
          },
        },
        [Algebra.Types.PATH]: {
          visitor: (path) => {
            const terms = [path.subject, path.object, path.graph];
            for (const term of terms) {
              if (term.termType === 'Variable') {
                vars.set(term.value, term);
              }
            }
          },
        },
        [Algebra.Types.VALUES]: {
          visitor: (values) => {
            for (const v of values.variables) {
              vars.set(v.value, v);
            }
          },
        },
      });
    }
    return Array.from(vars.values());
  }

  protected extractSubjectNamedNodesFromOperations(operations: Algebra.Operation[]): RDF.NamedNode[] {
    const namedNodes = new Map<string, RDF.NamedNode>();
    for (const op of operations) {
      algebraUtils.visitOperation(op, {
        [Algebra.Types.PATTERN]: {
          visitor: (pattern) => {
            if (pattern.subject.termType === 'NamedNode') {
              namedNodes.set(pattern.subject.value, pattern.subject);
            }
          },
        },
        [Algebra.Types.PATH]: {
          visitor: (path) => {
            if (path.subject.termType === 'NamedNode') {
              namedNodes.set(path.subject.value, path.subject);
            }
          },
        },
      });
    }
    return Array.from(namedNodes.values());
  }
}


export interface IAdaptiveJoinComponentSteMsArgs {
  id: number | string;
  joinEntries: IJoinEntryWithMetadata[];
  stemsControllerStream: StemsControllerStream;
  router: IStemsRouter;
  timestampGenerator: ITimestampGenerator;
  hashFn: HashFunction;
  joinFn: JoinFunction;
  dataFactory: RDF.DataFactory;
  metadata?: Record<string, any>;
  /**
   * Whether the component has a cartesian product, as its base operators were told. Computed from the join
   * entries when left out.
   */
  hasCartesian?: boolean;
}
