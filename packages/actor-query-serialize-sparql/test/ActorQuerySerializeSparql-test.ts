import { ActionContext, Bus } from '@comunica/core';
import '@comunica/utils-jest';
import type { IActionContext } from '@comunica/types';
import { AlgebraFactory } from '@comunica/utils-algebra';
import { DataFactory } from 'rdf-data-factory';
import { ActorQuerySerializeSparql } from '../lib/ActorQuerySerializeSparql';

const AF = new AlgebraFactory();
const DF = new DataFactory();

describe('ActorQuerySerializeSparql', () => {
  let bus: any;
  let context: IActionContext;

  beforeEach(() => {
    bus = new Bus({ name: 'bus' });
    context = new ActionContext();
  });

  describe('An ActorQuerySerializeSparql instance', () => {
    let actor: ActorQuerySerializeSparql;

    beforeEach(() => {
      actor = new ActorQuerySerializeSparql({ name: 'actor', bus });
    });

    describe('test', () => {
      it('should fail for non-sparql', async() => {
        await expect(actor.test({
          operation: <any> undefined,
          queryFormat: { language: 'graphql', version: '1.0' },
          context,
        })).resolves.toFailTest('This actor can only serialize SPARQL queries');
      });

      it('should pass non-sparql', async() => {
        await expect(actor.test({
          operation: <any> undefined,
          queryFormat: { language: 'sparql', version: '1.0' },
          context,
        })).resolves.toPassTestVoid();
      });
    });

    it('should run', async() => {
      await expect(actor.run({
        operation: AF.createProject(
          AF.createJoin([
            AF.createBgp([
              AF.createPattern(DF.variable('s'), DF.namedNode('ex:p'), DF.namedNode('ex:o')),
            ]),
            AF.createBgp([
              AF.createPattern(DF.variable('s'), DF.namedNode('ex:p2'), DF.namedNode('ex:o2')),
            ]),
          ]),
          [ DF.variable('s') ],
        ),
        queryFormat: { language: 'graphql', version: '1.0' },
        context,
      })).resolves.toEqual({ query: `SELECT ?s WHERE {
  ?s <ex:p> <ex:o> .
  ?s <ex:p2> <ex:o2> .
}` });
    });

    it('should run without indent', async() => {
      await expect(actor.run({
        operation: AF.createProject(
          AF.createJoin([
            AF.createBgp([
              AF.createPattern(DF.variable('s'), DF.namedNode('ex:p'), DF.namedNode('ex:o')),
            ]),
            AF.createBgp([
              AF.createPattern(DF.variable('s'), DF.namedNode('ex:p2'), DF.namedNode('ex:o2')),
            ]),
          ]),
          [ DF.variable('s') ],
        ),
        queryFormat: { language: 'graphql', version: '1.0' },
        context,
        indentWidth: 0,
      })).resolves.toEqual({ query: `SELECT ?s WHERE {
?s <ex:p> <ex:o> .
?s <ex:p2> <ex:o2> .
}` });
    });

    it('should run without indent and without newlines', async() => {
      await expect(actor.run({
        operation: AF.createProject(
          AF.createJoin([
            AF.createBgp([
              AF.createPattern(DF.variable('s'), DF.namedNode('ex:p'), DF.namedNode('ex:o')),
            ]),
            AF.createBgp([
              AF.createPattern(DF.variable('s'), DF.namedNode('ex:p2'), DF.namedNode('ex:o2')),
            ]),
          ]),
          [ DF.variable('s') ],
        ),
        queryFormat: { language: 'graphql', version: '1.0' },
        context,
        newlines: false,
        indentWidth: 0,
      })).resolves.toEqual({ query: `SELECT ?s WHERE { ?s <ex:p> <ex:o> . ?s <ex:p2> <ex:o2> . }` });
    });

    it('should write xsd:string literals as plain literals', async() => {
      await expect(actor.run({
        operation: AF.createProject(
          AF.createJoin([
            AF.createValues([ DF.variable('o') ], [
              { o: DF.literal('a') },
              { o: DF.literal('b', DF.namedNode('http://www.w3.org/2001/XMLSchema#string')) },
              { o: DF.literal('c', 'en') },
              { o: DF.literal('1', DF.namedNode('http://www.w3.org/2001/XMLSchema#integer')) },
              { o: DF.namedNode('ex:o') },
            ]),
            AF.createBgp([
              AF.createPattern(DF.variable('s'), DF.namedNode('ex:p'), DF.variable('o')),
              AF.createPattern(DF.variable('s'), DF.namedNode('ex:p2'), DF.literal('d')),
            ]),
          ], false),
          [ DF.variable('s') ],
        ),
        queryFormat: { language: 'sparql', version: '1.2' },
        context,
        newlines: false,
        indentWidth: 0,
      })).resolves.toEqual({
        query: `SELECT ?s WHERE { VALUES ?o { "a" "b" "c"@en "1"^^<http://www.w3.org/2001/XMLSchema#integer> <ex:o> } ?s <ex:p> ?o . ?s <ex:p2> "d" . }`,
      });
    });

    it('should write xsd:string literals in expressions as plain literals', async() => {
      await expect(actor.run({
        operation: AF.createProject(
          AF.createFilter(
            AF.createPattern(DF.variable('s'), DF.namedNode('ex:p'), DF.variable('o')),
            AF.createOperatorExpression('=', [
              AF.createTermExpression(DF.variable('o')),
              AF.createTermExpression(DF.literal('a')),
            ]),
          ),
          [ DF.variable('s') ],
        ),
        queryFormat: { language: 'sparql', version: '1.2' },
        context,
        newlines: false,
        indentWidth: 0,
      })).resolves.toEqual({ query: `SELECT ?s WHERE { ?s <ex:p> ?o . FILTER ( ( ?o = "a" ) ) }` });
    });
  });
});
