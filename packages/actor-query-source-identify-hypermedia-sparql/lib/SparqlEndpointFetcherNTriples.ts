import type * as RDF from '@rdfjs/types';
import { SparqlEndpointFetcher } from 'fetch-sparql-endpoint';
import { StreamParser } from 'n3';
import type { Readable } from 'readable-stream';

/**
 * A SPARQL endpoint fetcher that asks for CONSTRUCT and DESCRIBE results as N-Triples rather than Turtle.
 *
 * Turtle lets a server abbreviate literals, and a server that does so wrongly changes their datatype: Virtuoso
 * writes an `xsd:decimal` with an integral value, such as `"4587"^^xsd:decimal`, as the bare token `4587`, which
 * Turtle reads as an `xsd:integer`. N-Triples always states the datatype. Turtle is still accepted from servers
 * that do not offer N-Triples.
 */
export class SparqlEndpointFetcherNTriples extends SparqlEndpointFetcher {
  public static readonly CONTENTTYPE_TRIPLES = 'application/n-triples,text/turtle;q=0.9';

  public override async fetchTriples(endpoint: string, query: string): Promise<Readable & RDF.Stream> {
    const [ contentType, version, responseStream ] = await this.fetchRawStream(
      endpoint,
      query,
      SparqlEndpointFetcherNTriples.CONTENTTYPE_TRIPLES,
    );
    const parser = new StreamParser({
      format: contentType,
      // TODO: remove this once the n3 typings include these options
      // eslint-disable-next-line ts/ban-ts-comment
      // @ts-expect-error
      version,
      parseUnsupportedVersions: this.parseUnsupportedVersions,
    });
    // Errors are not forwarded by pipe, so an endpoint dropping the connection halfway through the body would
    // otherwise emit an error on a stream without listeners, which crashes the process
    responseStream.on('error', error => parser.emit('error', error));
    return <Readable & RDF.Stream> <unknown> responseStream.pipe(parser);
  }
}
