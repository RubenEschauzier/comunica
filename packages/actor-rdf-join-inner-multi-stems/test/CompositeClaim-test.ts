import { KeysMergeBindingsContext } from '@comunica/context-entries';
import { BindingsFactory } from '@comunica/utils-bindings-factory';
import type { Bindings } from '@comunica/utils-bindings-factory';
import type * as RDF from '@rdfjs/types';
import { DataFactory } from 'rdf-data-factory';
import { CompositeClaim } from '../lib/filters/CompositeClaim';

const DF = new DataFactory();
const BF = new BindingsFactory(DF);

const POD = (i: number): string => `http://ex.org/pods/${String(i).padStart(6, '0')}/`;

function tuple(entries: Record<string, RDF.Term>, sources?: string[]): Bindings {
  const binding = BF.bindings(Object.entries(entries).map(([ name, term ]) => [ DF.variable(name), term ]));
  return sources === undefined ? binding : binding.setContextEntry(KeysMergeBindingsContext.sourcesBinding, sources);
}

describe('CompositeClaim', () => {
  describe('registrationOf', () => {
    let claim: CompositeClaim;

    beforeEach(() => {
      claim = new CompositeClaim();
      claim.addDomain(POD(1), [ 'knows' ], true, [], 48);
      claim.addDomain(POD(2), [ 'knows' ], true, [], 38_094);
    });

    it('places an IRI anchor by its value', () => {
      expect(claim.registrationOf(tuple({ knows: DF.namedNode(`${POD(2)}card#k1`) }))).toBe(38_094);
      expect(claim.registrationOf(tuple({ knows: DF.namedNode(`${POD(1)}card#k1`) }))).toBe(48);
      expect(claim.registrationOf(tuple({ knows: DF.namedNode(`${POD(3)}card#k1`) }))).toBeUndefined();
    });

    it('places a blank node anchor by the pod the tuple came from', () => {
      // A friendship stored in the second pod's card only: the base operators produced it from parts stored
      // before the second pod's claim, so the composite tuple has to be compared against that claim, not
      // against the earlier one of the first pod (short-3 of SolidBench returned such friendships twice)
      expect(claim.registrationOf(tuple({ knows: DF.blankNode('k6299') }, [ POD(2) ]))).toBe(38_094);
      expect(claim.registrationOf(tuple({ knows: DF.blankNode('k6299') }, [ POD(1) ]))).toBe(48);
    });

    it('does not place a blank node anchor from a pod without a claim', () => {
      expect(claim.registrationOf(tuple({ knows: DF.blankNode('k1') }, [ POD(3) ]))).toBeUndefined();
    });

    it('places a blank node anchor only in a domain containing every source', () => {
      expect(claim.registrationOf(tuple({ knows: DF.blankNode('k1') }, [ POD(1), POD(2) ]))).toBeUndefined();
    });

    it('falls back to the earliest registration of any domain for a blank node anchor without sources', () => {
      expect(claim.registrationOf(tuple({ knows: DF.blankNode('k1') }))).toBe(48);
      expect(claim.registrationOf(tuple({ knows: DF.blankNode('k1') }, []))).toBe(48);
    });

    it('combines an IRI anchor with the sources of a blank node anchor', () => {
      const claim2 = new CompositeClaim();
      claim2.addDomain(POD(1), [ 'person', 'knows' ], true, [], 10);
      claim2.addDomain(POD(2), [ 'person', 'knows' ], true, [], 20);
      expect(claim2.registrationOf(tuple({ person: DF.namedNode(`${POD(2)}card#me`), knows: DF.blankNode('k') }, [ POD(2) ])))
        .toBe(20);
      expect(claim2.registrationOf(tuple({ person: DF.namedNode(`${POD(2)}card#me`), knows: DF.blankNode('k') }, [ POD(1) ])))
        .toBeUndefined();
    });
  });
});
