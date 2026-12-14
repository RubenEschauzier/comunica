import { DataFactory } from 'rdf-data-factory';
import { hasCartesianProduct } from '../lib/utils/JoinVariables';

const DF = new DataFactory();
const sets = (names: string[][]) => names.map(set => set.map(name => DF.variable(name)));

describe('hasCartesianProduct', () => {
  it('is false for entries connected through shared variables', () => {
    expect(hasCartesianProduct(sets([[ 'a', 'b' ], [ 'b', 'c' ], [ 'c', 'd' ]]))).toBe(false);
    expect(hasCartesianProduct(sets([[ 's', 'n' ], [ 's', 'k' ]]))).toBe(false);
  });

  it('is false for fewer than two entries', () => {
    expect(hasCartesianProduct(sets([]))).toBe(false);
    expect(hasCartesianProduct(sets([[ 'a' ]]))).toBe(false);
  });

  it('is true for an entry sharing no variable with any other', () => {
    expect(hasCartesianProduct(sets([[ 'a', 'b' ], [ 'b', 'c' ], [ 'd' ]]))).toBe(true);
  });

  it('is true for groups each connected inside but not to each other', () => {
    // Two chains hanging off one constant, such as <P> :x ?a . ?a :y ?b . <P> :z ?c . ?c :w ?d
    expect(hasCartesianProduct(sets([[ 'a' ], [ 'a', 'b' ], [ 'c' ], [ 'c', 'd' ]]))).toBe(true);
  });

  it('connects entries through a later entry', () => {
    expect(hasCartesianProduct(sets([[ 'a' ], [ 'c' ], [ 'a', 'c' ]]))).toBe(false);
  });
});
