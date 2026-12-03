import type {
  IActionQuerySerialize,
  IActorQuerySerializeOutput,
  IActorQuerySerializeArgs,
} from '@comunica/bus-query-serialize';
import { ActorQuerySerialize } from '@comunica/bus-query-serialize';
import type { TestResult, IActorTest } from '@comunica/core';
import { passTestVoid, failTest } from '@comunica/core';
import { toAst } from '@traqula/algebra-sparql-1-2';
import type { Algebra as TraqualAlgebra } from '@traqula/algebra-transformations-1-2';
import { traqulaIndentation } from '@traqula/core';
import { Generator } from '@traqula/generator-sparql-1-2';
import { CommonIRIs } from '@traqula/rules-sparql-1-1';
import type { SparqlQuery, TermLiteral } from '@traqula/rules-sparql-1-2';
import { AstFactory, AstTransformer } from '@traqula/rules-sparql-1-2';

/**
 * A comunica SPARQL Query Serialize Actor.
 */
export class ActorQuerySerializeSparql extends ActorQuerySerialize {
  private readonly astFactory = new AstFactory();
  private readonly astTransformer = new AstTransformer();

  public constructor(args: IActorQuerySerializeArgs) {
    super(args);
  }

  public async test(action: IActionQuerySerialize): Promise<TestResult<IActorTest>> {
    if (action.queryFormat.language !== 'sparql') {
      return failTest('This actor can only serialize SPARQL queries');
    }
    return passTestVoid();
  }

  public async run(action: IActionQuerySerialize): Promise<IActorQuerySerializeOutput> {
    const generator = new Generator({
      [traqulaIndentation]: action.newlines === false ? -1 : 0,
      indentInc: action.indentWidth ?? 2,
    });

    // This query source only handles the Known Algebra from @comunica/utils-algebra.
    // It will likely throw when unknown algebra operations are being translated
    // or the translation will not happen correctly.
    const ast = this.withPlainStrings(toAst(<TraqualAlgebra.Operation> action.operation));
    const query = generator.generate(ast).trim();

    return { query };
  }

  /**
   * Writes every literal of datatype xsd:string as a plain literal ("v" instead of "v"^^xsd:string).
   * In RDF 1.1 both are the same term, but some endpoints (Virtuoso) store plain literals untyped and match
   * none of them against an explicitly typed xsd:string.
   * @param ast The query AST.
   */
  protected withPlainStrings(ast: SparqlQuery): SparqlQuery {
    const F = this.astFactory;
    return this.astTransformer.transformNodeSpecific<'unsafe', SparqlQuery>(ast, {}, {
      term: {
        literal: {
          transform: (literal: TermLiteral) => F.isTermLiteralTyped(literal) &&
            !F.isTermNamedPrefixed(literal.langOrIri) &&
            literal.langOrIri.value === CommonIRIs.STRING ?
            F.termLiteral(literal.loc, literal.value) :
            literal,
        },
      },
    });
  }
}
