import type * as RDF from '@rdfjs/types';

/**
 * For each set of variables in `variableSets`, computes the distinct (sorted) intersections it
 * has with every other set. Two other sets producing the same intersection contribute only one
 * entry (exact array equality).
 *
 * This determines the hash keys a StemsOperatorStream must pre-index its tuples under: for it to
 * be probeable by another operator, it needs one key per distinct combination of variables it can
 * share with any other operator - the probe side computes the matching key from the arriving
 * intermediate result's own perspective (see BaseRouter#addOperatorIfOverlapping).
 *
 * `variableSets[i]` may represent a single join entry (as when called from
 * ActorRdfJoinMultiStems#getJoinVariables for base operators) or the union of several entries
 * merged into one composite resource (as when called from
 * StemsAdaptiveJoinComponent#computeJoinVariablesForSubset) - the intersection logic is identical
 * either way, since it only ever compares two variable sets against each other.
 */
export function computePairwiseJoinVariables(variableSets: RDF.Variable[][]): RDF.Variable[][][] {
  const result: RDF.Variable[][][] = [];

  for (let i = 0; i < variableSets.length; i++) {
    const outerVariablesByValue = new Map(variableSets[i].map(variable => [ variable.value, variable ]));
    const outerValues = [ ...outerVariablesByValue.keys() ];
    const overlapping: string[][] = [];

    for (let j = 0; j < variableSets.length; j++) {
      if (i === j) {
        continue;
      }
      const innerValues = new Set(variableSets[j].map(variable => variable.value));
      const intersection = outerValues.filter(value => innerValues.has(value)).sort();
      if (intersection.length === 0) {
        continue;
      }
      const alreadyPresent = overlapping.some(existing =>
        existing.length === intersection.length && existing.every((val, idx) => val === intersection[idx]));
      if (!alreadyPresent) {
        overlapping.push(intersection);
      }
    }

    result.push(overlapping.map(values => values.map(value => outerVariablesByValue.get(value)!)));
  }

  return result;
}

/**
 * Whether joining entries with these variable sets takes a cartesian product: whether the entries fall into more
 * than one group connected through shared variables. A join component can still hold such groups, connected
 * through a constant they have in common (as the patterns of a star around a constant subject are), which the
 * router follows without any variable to join on. Every operator then has to keep its tuples for probes sharing no
 * variable with it (see StemsOperatorStream#canBeCartesian).
 *
 * An entry sharing no variable with any other is such a group on its own, but two groups can also each be
 * connected inside, such as two chains hanging off one constant.
 */
export function hasCartesianProduct(variableSets: RDF.Variable[][]): boolean {
  if (variableSets.length < 2) {
    return false;
  }
  const reached = new Set<number>([ 0 ]);
  const reachedVariables = new Set(variableSets[0].map(variable => variable.value));
  let grown = true;
  while (grown) {
    grown = false;
    for (const [ i, variables ] of variableSets.entries()) {
      if (!reached.has(i) && variables.some(variable => reachedVariables.has(variable.value))) {
        reached.add(i);
        for (const variable of variables) {
          reachedVariables.add(variable.value);
        }
        grown = true;
      }
    }
  }
  return reached.size < variableSets.length;
}
