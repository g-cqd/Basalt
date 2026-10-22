---
status: accepted
date: 2026-10-22
---

# 0004 — Constrained decoding reads its schema from, and is judged by, AemiJSON

## Context

Constrained decoding makes a sampler unable to write a document its schema forbids, by masking the logits of
every token that would leave the set of valid documents. The first version of this was a hand-written byte
automaton for one shape (an object of bounded integers), and the natural extension was to write more of the
same: strings, escapes, numbers, UTF-8, nesting, and a schema type of its own.

That is a second opinion about what valid JSON is, held in this repository, when AemiJSON already holds the
first: a strict RFC 8259 reader that passes the full JSONTestSuite, a JSON Schema validator, and, through
AemiKernel, the ecosystem's definition of well-formed UTF-8. The first draft of `BasaltStructured` wrote its
own, and was reworked on the owner's objection.

## What AemiJSON cannot be, measured

The obvious move is to use AemiJSON's `JSONEventStreamReader`, a push-based incremental parser, as the stepper,
asking "is this next byte legal" by copying the reader and feeding it one byte. Measured on AemiJSON's `main`
(`e8a6b0e`), and identically on the older revision first tried:

- It refuses a lone continuation byte and a raw newline inside a string **as they arrive**. That is good.
- It accepts `ED A0`, the start of a surrogate, and would refuse the sequence only once it completed. A mask
  built on that allows a prefix no byte can finish.
- Copying it and feeding one byte costs **115 ns**, because the reader owns a buffer. Over a 128k-token
  vocabulary that is about 44 ms for one mask.
- Its state is not `Hashable`, so a mask cannot be cached by state. Generation revisits states constantly.

None of this is a defect in AemiJSON: it is a parser for documents and event streams, and it is good at that.
A mask needs a value-type state that is hashable, exact about prefixes and cheap to step. A byte-prefix
automaton of that shape belongs in AemiJSON, and a proposal to put it there is roadmap 0012. Until then
Basalt holds the thinnest possible one.

## Decision

1. **AemiJSON owns what valid JSON is.** `BasaltStructured` reads the schema as a JSON Schema document
   through AemiJSONCore, so a client hands it the schema it already has, and there is no schema type of
   Basalt's own. The tests judge the grammar with AemiJSON's strict parser and JSON Schema validator, and the
   test target is the only place the umbrella product, with swift-syntax, is linked.
2. **AemiKernel owns what a well-formed string is.** The automaton derives which byte may follow each UTF-8
   lead byte by asking AemiKernel's validator, and a test compares the two exhaustively for two bytes and by
   sampling for three and four. No RFC 3629 table is restated.
3. **Basalt owns only the per-byte stepper**, and refuses by name every schema keyword it cannot honour
   (`$ref`, `anyOf`, a union of types, a `pattern`, an optional property, `uniqueItems`) instead of ignoring
   it, because an ignored keyword is a forbidden document the sampler may still write.
4. **The stepper is a pushdown automaton over a compiled node table, with a hashable value state**, so a
   mask is a function of the state and is cached by it, bounded to 4 million token identifiers.
5. **A byte trie over the vocabulary is walked with the grammar**, pruning whole subtrees, in the generic
   `BasaltCore` (`ByteGrammar`, `GrammarConstraint`, `TokenTrie`), which knows nothing about JSON. The
   walk is `@inlinable`: without it, the generic walk over another module's grammar runs through unspecialized
   witnesses and is about ten times slower.
6. **Dependencies.** AemiJSON and aemi are pinned by revision in the default graph, the two revisions that
   AemiJSON's `main` names together. This amends ADR-0001's point 6: aemi is no longer behind `BASALT_DEV`.

## Consequences

- The numbers that justify the design are in the diary. The headline: where the grammar prunes (a key, an
  enumeration, a bounded integer) a mask over 128,000 tokens costs 6 to 23 microseconds where a scan of every
  spelling costs 11 to 13 milliseconds; a cached mask costs 50 microseconds including the logit row.
- The honest weakness: where nearly every token is legal (the body of an unbounded string) one cold mask is
  about 45 ms, worse than a flat scan's 28 ms. It is cached, so it is paid once per distinct state; a string
  with a length cap has one state per length and pays it for each (roadmap 0013).
- Property order follows the schema document and every property is required. Optional properties and unions
  would make the automaton nondeterministic, and are roadmap 0014.
- Surrogate escapes (`\ud800` to `\udfff`) are refused, paired or not, and an exponent is at most two digits.
  Both are valid JSON that a strict consumer rejects or overflows on, found by checking the grammar against
  AemiJSON and Foundation's parser, and a sampler should not be offered them.
