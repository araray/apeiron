# Golden requests (API-01/02): one CQL 2 statement per line, each run as one
# aprn_v2_execute call, in order, on one session opened with transient
# experiments over the field-notes arena. See README.md.
STATS
HELP PATHFIND
SEARCH "ice ocean salt" k=3 mode=dense AS matches
NEAREST 0 k=3
PATHFIND 0 TO 7 mode=shortest AS original
PATHFIND 0 TO 7 mode=alternatives
PREDICT method=ch3_l2_v1 max=10 AS bridges
HOMOLOGY sample=8
COMMUNITY
MAPPER
CONSISTENCY
SELECT * FROM nodes LIMIT 3
EXPLAIN PATHFIND 0 TO 7
PATHFIND 0 TO 99999
FORK rain FROM base
USE rain
APPLY bridges max=1
EXCLUDE PASSAGE "3"
COMPARE rain WITH base measures="edges,paths,source_coverage" reference=original
SAVE rain AS "rain.json"
RESTORE again FROM "rain.json"
UNDO
UNDO
UNDO
USE base
DISCARD again
PACKET "why is the ocean salty" budget=400 facets="salt|ice" against="the ocean is fresh water" task="golden"
PACKET "ocean" budget=60 facets="salt|zzzqqq" mode=lexical tokenizer=bytes
