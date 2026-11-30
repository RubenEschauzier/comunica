import { KeysMergeBindingsContext } from '@comunica/context-entries';
import type { Bindings } from '@comunica/utils-bindings-factory';
import type { StemsOperatorStream } from '../StemsOperatorStream';
import type { IBoundValues } from './DelegatedPatternsFilter';
import { boundValueKey, isDomainDelimited, isWithinDomain } from './DelegatedPatternsFilter';

/**
 * What a composite resource operator claims: the subject domains of the pods answering it, and how the
 * base operators it covers drop what falls within them. The router uses it to decide, per tuple, which
 * of the alternative routes over the composite's block can still produce anything (claim-directed
 * routing):
 * - A composite resource's tuples have all their IRI anchors within the domain of the pod they came from,
 *   as the composite source drops any other. A tuple binding an anchor to an IRI outside every domain
 *   therefore never joins the composite.
 * - A base route completing the block drops a mapping whose anchors all lie within one domain, once that
 *   domain's filters are registered. A tuple binding every anchor within a domain therefore completes the
 *   block over base operators only with base tuples stored before those filters were.
 */
export class CompositeClaim {
  /**
   * Names of the variable anchors, the same for every domain. Undefined until the first domain is added.
   */
  public anchorVars: string[] | undefined;
  /**
   * False once two domains declared different anchors, after which nothing is decided from the claim.
   */
  public consistent = true;
  /**
   * The base operators filtering the block's mappings on insertion, or an empty list when the
   * controller filters them on every intermediate result instead. Undefined while that is unknown.
   */
  public baseFilterOperators: StemsOperatorStream[] | undefined;
  /**
   * Per domain, whether filters dropping the block's mappings within it were registered.
   */
  private readonly domains = new Map<string, boolean>();
  /**
   * Per domain with registered filters, the timestamp taken when the first of them was registered.
   */
  private readonly registrations = new Map<string, number>();
  /**
   * Per domain answered by bound requests, the values each request was sent with and the timestamp taken
   * when it was registered. A domain answered by a whole request as well uses that one's registration.
   */
  private readonly boundRegistrations = new Map<string, { bound: IBoundValues; registeredAt: number }[]>();
  /**
   * Whether any domain is answered by bound requests only for some values. Claim-directed routing does
   * not decide anything then, as a domain no longer says the composite holds every tuple within it.
   */
  public hasBound = false;
  private readonly lengths: number[] = [];

  public addDomain(
    domain: string,
    anchorVars: string[],
    filtered: boolean,
    filterOperators: StemsOperatorStream[],
    registeredAt: number,
    bound?: IBoundValues,
  ): void {
    if (this.anchorVars === undefined) {
      this.anchorVars = anchorVars;
    } else if (this.anchorVars.length !== anchorVars.length ||
      this.anchorVars.some((name, i) => name !== anchorVars[i])) {
      this.consistent = false;
    }
    if (filtered) {
      // The covered operators that get a filter only depend on the block and its anchors, the same
      // for every domain
      this.baseFilterOperators = filterOperators;
    }
    this.domains.set(domain, (this.domains.get(domain) ?? false) || filtered);
    if (filtered && bound !== undefined) {
      this.hasBound = true;
      const requests = this.boundRegistrations.get(domain) ?? [];
      requests.push({ bound, registeredAt });
      this.boundRegistrations.set(domain, requests);
    } else if (filtered && !this.registrations.has(domain)) {
      this.registrations.set(domain, registeredAt);
    }
    if (!this.lengths.includes(domain.length)) {
      this.lengths.push(domain.length);
    }
  }

  /**
   * The domains containing the value, of which there is more than one only if domains are nested.
   */
  public domainsOf(value: string): string[] {
    const found: string[] = [];
    for (const length of this.lengths) {
      if (length > value.length) {
        continue;
      }
      const domain = value.slice(0, length);
      if (this.domains.has(domain) && isWithinDomain(value, domain)) {
        found.push(domain);
      }
    }
    return found;
  }

  /**
   * False when the composite resource provably has no tuple the binding can join: some IRI anchor it
   * binds lies in no domain together with the other IRI anchors it binds.
   */
  public canJoin(binding: Bindings): boolean {
    if (!this.consistent || this.hasBound || this.anchorVars === undefined) {
      return true;
    }
    let candidates: string[] | undefined;
    for (const name of this.anchorVars) {
      const term = binding.get(name);
      // A blank node is matched on the documents it came from, not on its value
      if (term === undefined || term.termType === 'BlankNode') {
        continue;
      }
      if (candidates === undefined) {
        candidates = this.domainsOf(term.value);
      } else {
        candidates = candidates.filter(domain => isWithinDomain(term.value, domain, isDomainDelimited(domain)));
      }
      if (candidates.length === 0) {
        return false;
      }
    }
    return true;
  }

  /**
   * For a tuple of the composite resource, the timestamp taken when the claim of its domain was registered:
   * the base operators produce its solution of the block if they stored all of its parts before then. The
   * earliest when its anchors lie in several nested domains, as the base operators drop a solution any of
   * them claims. Undefined when no claim with registered filters covers it, so the base operators keep
   * every solution they produce for it.
   */
  public registrationOf(binding: Bindings): number | undefined {
    if ((this.registrations.size === 0 && this.boundRegistrations.size === 0) || !this.consistent ||
      this.anchorVars === undefined) {
      return undefined;
    }
    const registered = (domain: string): boolean =>
      this.registrations.has(domain) || this.boundRegistrations.has(domain);
    let candidates: string[] | undefined;
    let blankNodeAnchor = false;
    for (const name of this.anchorVars) {
      const term = binding.get(name);
      if (term === undefined) {
        return undefined;
      }
      // A blank node anchor is placed by the source of the tuple below, not by its value
      if (term.termType === 'BlankNode') {
        blankNodeAnchor = true;
        continue;
      }
      candidates = candidates === undefined ?
        this.domainsOf(term.value).filter(registered) :
        candidates.filter(domain => isWithinDomain(term.value, domain, isDomainDelimited(domain)));
      if (candidates.length === 0) {
        return undefined;
      }
    }
    // The composite source names the pod a tuple came from as its source, as the documents of a base tuple are
    // its sources, by which the base operators place a blank node anchor: the tuple lies in the domains
    // containing every source. Without sources, the earliest registration of any domain is used: the base
    // operators then keep at least the solutions this lets through, so it can produce a solution twice, but
    // never lose one
    const sources = blankNodeAnchor ? binding.getContextEntry(KeysMergeBindingsContext.sourcesBinding) : undefined;
    if (sources !== undefined && sources.length > 0) {
      const containsSources = (domain: string): boolean => {
        const delimited = isDomainDelimited(domain);
        return sources.every(source => isWithinDomain(source, domain, delimited));
      };
      candidates = (candidates ?? this.domainsOf(sources[0]).filter(registered)).filter(containsSources);
      if (candidates.length === 0) {
        return undefined;
      }
    }
    const domains = candidates ?? [ ...new Set([ ...this.registrations.keys(), ...this.boundRegistrations.keys() ]) ];
    let earliest: number | undefined;
    const consider = (registeredAt: number): void => {
      earliest = earliest === undefined ? registeredAt : Math.min(earliest, registeredAt);
    };
    for (const domain of domains) {
      const whole = this.registrations.get(domain);
      if (whole !== undefined) {
        consider(whole);
      }
      // A bound request claims the tuple when the tuple binds its variable to one of the values it was sent
      // with, which every tuple of the request does
      for (const { bound, registeredAt } of this.boundRegistrations.get(domain) ?? []) {
        const term = binding.get(bound.variable);
        if (term !== undefined && bound.values.has(boundValueKey(term))) {
          consider(registeredAt);
        }
      }
    }
    return earliest;
  }

  /**
   * The domain with registered filters that contains every anchor of the binding, which must bind each of
   * them to an IRI. Undefined when there is none.
   */
  public filteredDomainOfAll(binding: Bindings): string | undefined {
    if (!this.consistent || this.hasBound || this.anchorVars === undefined || this.anchorVars.length === 0) {
      return undefined;
    }
    let candidates: string[] | undefined;
    for (const name of this.anchorVars) {
      const term = binding.get(name);
      if (term === undefined || term.termType !== 'NamedNode') {
        return undefined;
      }
      candidates = candidates === undefined ?
        this.domainsOf(term.value).filter(domain => this.domains.get(domain)) :
        candidates.filter(domain => isWithinDomain(term.value, domain, isDomainDelimited(domain)));
      if (candidates.length === 0) {
        return undefined;
      }
    }
    return candidates?.[0];
  }
}
