# Entity alignment across a complete equivalence group

The planner resolves omitted keys for the whole connected component of
model-declared `keyed_reuse` relationships. It chooses a shared structural
coordinate and records each occurrence's path through actual FKs. It does not
compare unrelated local row IDs or copy another member's canonical value.

Versions: semantic compiler 13, prompt 14, validator 15, generation-group compiler
3, vocabulary preparation 2. Attribute contracts remain format 0.2.

## Planning

`contracts/entity_alignment.py` enumerates forward PK/FK paths under a bounded
path inventory. Each member needs one unambiguous route to a common anchor. The
planner selects the unique candidate with smallest total path length. Partial
explicit keys restrict routes; complete explicit coordinates remain authoritative.
Multiple roles, tied anchors, missing paths and conflicting explicit keys require
clarification. Field/table names do not establish relationships.

For `Event -> Entity -> Snapshot`, with equivalent names in all three tables,
the common coordinate can be `Snapshot.ID`. Entity follows one FK; Event follows
two. All members use the same coordinate even when local IDs differ and FK values
are shuffled or repeated. A unique common forward coordinate avoids needing an
invented inverse mapping.

Prepared relationships preserve planner-owned `source_key_path`, `target_key_path`
and `alignment_target`; these are hidden from the model-facing schema. Runtime
group members use `key_path` and `key_target` column IDs. Traversed FK columns and
the terminal PK become graph inputs, generated before the group. Group IDs include
these bindings. Both relationship endpoints are covered by the group's law, so
unassigned source members do not need independent model decisions.

Identical semantic resources assigned under different IDs can be coalesced when
the model explicitly declares their fields equivalent. Incompatible laws require
resolution. The original intent and coalescing decisions remain preserved.

## Generation and validation

Generation resolves paths through existing row-membership pointers and a bounded
parent-row cache. It generates canonical group records in batches by resolved key,
then applies member renderings. It does not retain a population-sized canonical
name lookup.

The existing post-generation checks use a temporary disk index of resolved keys
and row ordinals for multi-hop relationships. Attribute values remain in the normal
row store. The temporary index is removed after validation. Coverage policies,
private join observations and exported alignment labels use the resolved paths.
Direct-key checks remain available for direct and explicit relationships.

These are forward structural paths. Groups without one unambiguous reachable
coordinate need explicit keys or another reviewed strategy. The planner does not
invent entity matches, inverse mappings or additional foreign keys.

## Validation and live rerun

216 targeted regressions passed, including the saved Qwen account-name binding
failure, unequal table sizes with shuffled/repeated references, semantic case
renderings, chunk sizes 1/3, relationship-order invariance, resource aliases and
absence of canonical lookup copies.

The fresh live experiment is in
[`retail_shared_v3_qwen_group_alignment_20261121`](../contract_runs/retail_shared_v3_qwen_group_alignment_20261121/README.md),
with assurance off and 10 requested rows per table (70 total). Its `RESULTS.md`
records the actual outcome. Offline tests do not establish live-model success,
domain realism or scalable throughput.
