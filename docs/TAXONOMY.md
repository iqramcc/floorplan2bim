# Research taxonomy: cubicasa-coarse11-v2

This is a **custom coarse 11-class task**, not CubiCasa5K's original output taxonomy.
Numeric IDs and head sizes stay stable. Results must not be compared directly with
published scores on a different class set. Original SVGs retain the fine labels.

| Source token(s) | Previous output | Current output | Reason |
|---|---|---|---|
| Outdoor | 6 Balcony | 6 Outdoor | Outdoor annotations do not establish a balcony |
| Hall | implicit 10 Undefined | 5 Entry | Explicit circulation grouping |
| LivingRoom; Bedroom; Kitchen | 1; 2; 3 | unchanged | Preserve explicit semantics |
| Bath, Sauna | 4 Bath | unchanged | Coarse sanitary/wet-space group; not identical functions |
| Entry, DraughtLobby | 5 Entry | unchanged | Coarse circulation group |
| Undefined, Closet, UserDefined | 10 Undefined | unchanged, explicit residual | No compatible dedicated output channel |
| Room, Storage, Utility, Dining, TechnicalRoom, Garage, DressingRoom, Den, CarPort, Alcove, Office, Elevated, Attic, RecreationRoom, Basement, Library, SwimmingPool, RetailSpace, Elevator, OpenToBelow, Garbage, ExerciseRoom, Bar | implicit 10 Undefined | explicit 10 Undefined | Do not invent bedrooms/living rooms to improve a coverage statistic |
| Wall, Door, Window | 7, 8, 9 | unchanged | Typed parent groups, independent of room subtype |

Legacy aliases remain in config but their presence is not evidence that they occur
in the official data. The new schema is fingerprinted into caches and checkpoints.
Unknown tokens fail the cache-build audit, even below 5%; malformed SVGs fail too.

Audit on 2026-09-28: 5,000 SVGs, 61,394 Space groups, 35 distinct observed room tokens,
zero unknown tokens. This is **vocabulary coverage only**, not a semantic-quality
improvement claim. Most residual-class membership is unchanged. The old statement
that unmapped labels "fully explain" prediction frequencies is not established by
this audit; that requires training comparisons. Counts are groups, not pixel areas.

The earlier handoff already inspected all splits. Disclose that annotation vocabulary
inspection; freeze this map before fitting models. Use training labels to choose any
future expanded taxonomy, weights, or frequency thresholds. Do not optimize mapping
choices on test performance. Since time is available, compare this coarse schema with
a richer source-aligned room taxonomy in a separately versioned experiment. Report
source subtype retention and confusion, not only pooled 11-class mIoU.

All rebuilt caches are incompatible with older manifests. There are no recovered
hackathon task weights; the local HRNet checkpoint is ImageNet initialization only.
