import { Bindings } from "@comunica/utils-bindings-factory";
import type * as RDF from "@rdfjs/types";
import { bitForIndex, getSetBitIndexes, hasAllBits, isDisjointMask } from "../utils/BitUtils";

/**
 * Characters that may follow a subject domain without the term leaving it: a path
 * separator, a fragment, or a query. Checking one of these is what stops a domain from
 * capturing a sibling that merely shares a prefix of its name, such as `/posts`
 * capturing `/posts-archive`.
 */
const CHAR_SLASH = 47;
const CHAR_HASH = 35;
const CHAR_QUESTION = 63;

/**
 * Whether a domain already ends on a separator, in which case a value starting with it is
 * inside it and no boundary character has to be inspected. Worth hoisting out of a loop
 * when the same domain is tested against many values.
 */
export function isDomainDelimited(domain: string): boolean {
  const lastChar = domain.charCodeAt(domain.length - 1);
  return lastChar === CHAR_SLASH || lastChar === CHAR_HASH;
}

/**
 * Whether a term or document URI lies within a domain.
 * @param domainIsDelimited Pass the precomputed `isDomainDelimited(domain)` on paths that
 * test many values against one domain; it is derived per call otherwise.
 */
export function isWithinDomain(
  value: string,
  domain: string,
  domainIsDelimited: boolean = isDomainDelimited(domain),
): boolean {
  if (!value.startsWith(domain)) {
    return false;
  }
  if (domainIsDelimited || value.length === domain.length) {
    return true;
  }
  const boundary = value.charCodeAt(domain.length);
  return boundary === CHAR_SLASH || boundary === CHAR_HASH || boundary === CHAR_QUESTION;
}

/**
 * The key a bound value is compared under: the term itself, so that equal IRIs or literals match and
 * different term types never do.
 */
export function boundValueKey(term: RDF.Term): string {
  if (term.termType === 'Literal') {
    return `L|${term.value}|${term.datatype.value}|${term.language}`;
  }
  return `${term.termType}|${term.value}`;
}

/**
 * A bound composite request: the composite resource answered its block only for the mappings binding
 * the variable to one of the values sent with the request.
 */
export interface IBoundValues {
  variable: string;
  values: Set<string>;
}

export interface IDelegatedPatterns {
  // /**
  //  * Routing bits mask of all operators covered by the delegated
  //  */
  // blockMask: number;
  // /**
  //  * The index of the operator associated with the composite resource (CR)
  //  * answering the delegated patterns
  //  */
  // ownerOperatorIndex: number;
  // /**
  //  * The variables that must be within authoritative domain of the CR for the
  //  * associated bindings to be covered by the CR.
  //  */
  // anchorVars: string[];
  // /**
  //  * The authority scope of the CR: the space of subjects it answers for in full. A
  //  * mapping is claimed by the CR exactly when all of its anchors fall in this space, so
  //  * the space has to be one the CR is complete for. Where a CR aggregates only part of
  //  * the pod publishing it, this is that part and not the pod, since the pod hosts
  //  * subjects the CR never saw and whose mappings it therefore cannot supply.
  //  */
  // subjectDomain: string;
  // /**
  //  * The domains (selectors)
  //  */
  // domains: IParsedUri[];
  shouldFilter: (
    binding: Bindings,
    doneMask: number,
    crMask: number,
    partTimestamps?: number[],
    crDoneMask?: number,
  ) => boolean;
}


export class DelegatedPatternsFilter implements IDelegatedPatterns {
  /**
   * Bit of the owning composite resource
   */
  public readonly ownerBit: number;

  /**
   * Whether the subject domain already ends on a separator, in which case a term
   * starting with it is inside it and no boundary character has to be inspected.
   */
  private readonly subjectDomainIsDelimited: boolean;

  /**
   * The join entries of the block, by operator index.
   */
  private readonly blockIndexes: number[];

  /**
   * Readable so that DelegatedPatternsFilterIndex can group filters that differ in their domain alone.
   * @param registeredAt The timestamp taken when the claim was registered: tuples stored before it have
   * a lower one, tuples stored after it a higher one. The base operators produce a solution of the block
   * within the domain exactly when they stored all of its parts before then, and the composite resource
   * produces it otherwise (see StemsOperatorStream#isCoveredByProducedBaseTuples). Which part arrives
   * last decides nothing, so this holds whatever the block's shape. In a star every pattern binds the
   * anchor, so a later part is dropped as soon as it is stored. In a chain a pattern binding only part
   * of the anchors cannot tell yet whether its tuple lies in the domain, so the result holding it is
   * dropped once it binds all anchors, from the timestamps it carries.
   * @param bound For a bound request, the variable and values it was sent with: the resource only claims
   * the mappings binding the variable to one of them, so a mapping leaving it unbound is not decided yet.
   */
  public constructor(
    public readonly blockMask: number,
    public readonly ownerOperatorIndex: number,
    public readonly anchorVars: string[],
    public readonly sourceExtractor: (binding: Bindings) => string[],
    public readonly subjectDomain: string,
    public readonly registeredAt = Number.NEGATIVE_INFINITY,
    public readonly bound?: IBoundValues,
  ){
    this.ownerBit = bitForIndex(ownerOperatorIndex);
    this.subjectDomainIsDelimited = isDomainDelimited(subjectDomain);
    this.blockIndexes = getSetBitIndexes(blockMask);
  }

  /**
   * Whether the mapping lies in the part of the block delegated to this composite
   * resource, and may therefore be discarded by the operator holding it.
   * @param partTimestamps For an intermediate result, the timestamps of the tuples it joined (see
   * IStemsBindingsMetadata#partTimestamps): it is only discarded when it joined a part of the block stored
   * after the claim was registered. Omitted for a tuple being stored, which is such a part itself.
   * @param crDoneMask The join entries the mapping got from composite resources (the union of their blocks).
  */
  public shouldFilter(
    binding: Bindings,
    doneMask: number,
    crMask: number,
    partTimestamps?: number[],
    crDoneMask = 0,
  ): boolean {
    // Don't filter bindings touched by the CR that created this filter.
    if (!isDisjointMask(crMask, this.ownerBit)){
      return false;
    }
    // Nor bindings that got the whole block from other CRs: the filter drops the block's solutions the base
    // operators produce within the domain, and these come from a CR claiming them itself. That is a CR whose
    // block extends this one on the same pod (a star together with the hop hanging off it), as CRs whose
    // blocks overlap otherwise claim disjoint domains.
    if (hasAllBits(crDoneMask, this.blockMask)) {
      return false;
    }

    // If no overlap between block and the involved operators in the binding
    // we never filter.
    if (isDisjointMask(doneMask, this.blockMask)){
      return false;
    }

    if (partTimestamps !== undefined && !this.hasPartStoredAfterRegistration(partTimestamps)) {
      return false;
    }

    // A blank node carries no domain to compare against, so its membership is settled by
    // the document it was read from instead of by its value.
    let hasBlankNodeAnchor = false;

    // An empty anchor set means every anchor was a constant discharged at registration,
    // in which case any mapping reaching this point is delegated.
    for (const anchor of this.anchorVars){
      const anchorBinding = binding.get(anchor);
      if (!anchorBinding){
        return false;
      }
      if (anchorBinding.termType === 'BlankNode'){
        hasBlankNodeAnchor = true;
        continue;
      }
      if (!this.withinSubjectDomain(anchorBinding.value)){
        return false;
      }
    }

    if (hasBlankNodeAnchor && !this.sourcesWithinSubjectDomain(binding)){
      return false;
    }

    if (this.bound !== undefined) {
      const term = binding.get(this.bound.variable);
      if (term === undefined || !this.bound.values.has(boundValueKey(term))) {
        return false;
      }
    }

    return true;
  }

  private hasPartStoredAfterRegistration(partTimestamps: number[]): boolean {
    for (const index of this.blockIndexes) {
      const timestamp = partTimestamps[index];
      if (timestamp !== undefined && timestamp > this.registeredAt) {
        return true;
      }
    }
    return false;
  }

  /**
   * Whether a term or document URI lies within the subject domain.
  */
  public withinSubjectDomain(value: string): boolean {
    return isWithinDomain(value, this.subjectDomain, this.subjectDomainIsDelimited);
  }

  /**
   * Whether every document contributing to the mapping lies within the subject domain.
   * If the binding contains sources used to answer the triple pattern that are outside
   * this block, these sources may prevent pruning while the block is completely within
   * the subject domain. This can cause duplicates.
  */
  public sourcesWithinSubjectDomain(binding: Bindings): boolean {
    const sources = this.sourceExtractor(binding);
    if (sources.length === 0){
      return false;
    }
    for (const source of sources){
      if (!this.withinSubjectDomain(source)){
        return false;
      }
    }
    return true;
  }
}

