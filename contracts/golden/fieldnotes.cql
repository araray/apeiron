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
RERANK "salt in the ocean" candidates="passage:bfecff2d12073ab689c69216407b202758864fc1bf0142700d5cc008c33df3cb,passage:2e9d1e284bf43a1bf96fa2038217851714569a5da158ead2d31e00d4ccd8f42e,passage:d87d51545003250c358e11535019f4e2779dcfe020c78c6eff35e59fec92028c" upstream="golden@1" k=2 expand=2
RERANK "salt" candidates="passage:b9b1098c60f7ac5db58fe9b8e95abfd8329f880f8a4d924c8bba1f41aafa3ab6,passage:0000000000000000000000000000000000000000000000000000000000000000" mode=lexical
MAPPER intervals=4 overlaps="0.1|0.3" lenses="degree|density"
LINK 0 TO 7 method=ch3_l3_v1
LINK 0 TO 7 exclude="1|2" exclude_edges="3-4"
PATHFIND 0 TO 7 mode=fragility ceiling=3
SUBSTITUTE matches k=2
PACKET "why is the ocean salty" budget=120 facets="salt|ice" tokenizers="estimate,bytes"
HOMOLOGY mode=landmarks sample=5 max_dim=0 seeds=3
