import time
import duckdb

con = duckdb.connect("dataset/er.duckdb")
con.execute("SET temp_directory='dataset/duck_tmp'")

SAMPLE_N = 50_000
NAME_DF_CAP = 3000
ADDR_DF_CAP = 200
TOPK = 50


def run(sql, label):
    t = time.time()
    con.execute(sql)
    print(f"{label}: {time.time() - t:.0f}s", flush=True)


def show(title, sql):
    print("\n==", title)
    print(con.sql(sql).df().to_string(index=False), flush=True)


def load(name, path):
    con.sql(f"""
        CREATE OR REPLACE TABLE {name} AS
        SELECT * FROM read_csv('{path}', delim='\\t', header=true,
                               quote='', escape='', all_varchar=true)
    """)


for split in ["train", "test"]:
    for i in (1, 2, 3):
        load(f"{split}_s{i}", f"dataset/{split}/{split}_source{i}.tsv")
load("gt", "dataset/train/train_ground_truth.tsv")

run("""
CREATE OR REPLACE TABLE norm AS
SELECT entity_id, country,
  trim(regexp_replace(lower(strip_accents(coalesce(business_name, ''))), '[^a-z0-9]+', ' ', 'g')) AS name_n,
  trim(regexp_replace(lower(strip_accents(coalesce(business_address, ''))), '[^a-z0-9]+', ' ', 'g')) AS addr_n
FROM (
  SELECT entity_id, business_name, business_address, country FROM train_s1
  UNION ALL SELECT entity_id, business_name, business_address, country FROM train_s2
  UNION ALL SELECT entity_id, business_name, business_address, country FROM train_s3)
""", "normalize")

con.execute("SELECT setseed(0.42)")
run(f"CREATE OR REPLACE TABLE smp AS SELECT entity_id FROM train_s1 ORDER BY random() LIMIT {SAMPLE_N}", "sample")

run("""
CREATE OR REPLACE TABLE name_tok AS
SELECT DISTINCT entity_id, country, tok FROM (
  SELECT entity_id, country, unnest(string_split(name_n, ' ')) AS tok FROM norm)
WHERE length(tok) >= 3
""", "name tokens")
run("""
CREATE OR REPLACE TABLE name_df AS
SELECT country, tok, count(*) AS df FROM name_tok WHERE entity_id NOT LIKE 'S1-%' GROUP BY 1, 2
""", "name df")
run("CREATE OR REPLACE TABLE s1_tok AS SELECT t.* FROM name_tok t JOIN smp USING (entity_id)", "s1 name tokens")
run(f"""
CREATE OR REPLACE TABLE pool_tok AS
SELECT t.entity_id, t.country, t.tok, d.df FROM name_tok t JOIN name_df d USING (country, tok)
WHERE t.entity_id NOT LIKE 'S1-%' AND d.df <= {NAME_DF_CAP}
""", "pool name tokens")
run(f"""
CREATE OR REPLACE TABLE cand_name AS
WITH j AS (
  SELECT a.entity_id AS s1, b.entity_id AS cand, sum(1.0 / b.df) AS w
  FROM s1_tok a JOIN pool_tok b ON a.country = b.country AND a.tok = b.tok
  GROUP BY 1, 2)
SELECT s1, cand FROM (SELECT *, row_number() OVER (PARTITION BY s1 ORDER BY w DESC) AS rn FROM j)
WHERE rn <= {TOPK}
""", "name candidates")

run("""
CREATE OR REPLACE TABLE addr_tok AS
SELECT DISTINCT entity_id, country, tok FROM (
  SELECT entity_id, country, unnest(string_split(addr_n, ' ')) AS tok FROM norm WHERE addr_n <> '')
""", "address tokens")
run("""
CREATE OR REPLACE TABLE addr_key AS
SELECT DISTINCT n.entity_id, n.country, regexp_replace(n.tok, '^0+', '') || '|' || w.tok AS k
FROM addr_tok n JOIN addr_tok w ON n.entity_id = w.entity_id
WHERE regexp_matches(n.tok, '[0-9]') AND NOT regexp_matches(w.tok, '[0-9]') AND length(w.tok) >= 4
""", "address keys")
run("""
CREATE OR REPLACE TABLE addr_df AS
SELECT country, k, count(*) AS df FROM addr_key WHERE entity_id NOT LIKE 'S1-%' GROUP BY 1, 2
""", "address df")
run("CREATE OR REPLACE TABLE s1_key AS SELECT t.* FROM addr_key t JOIN smp USING (entity_id)", "s1 address keys")
run(f"""
CREATE OR REPLACE TABLE pool_key AS
SELECT t.entity_id, t.country, t.k, d.df FROM addr_key t JOIN addr_df d USING (country, k)
WHERE t.entity_id NOT LIKE 'S1-%' AND d.df <= {ADDR_DF_CAP}
""", "pool address keys")
run(f"""
CREATE OR REPLACE TABLE cand_addr AS
WITH j AS (
  SELECT a.entity_id AS s1, b.entity_id AS cand, sum(1.0 / b.df) AS w
  FROM s1_key a JOIN pool_key b ON a.country = b.country AND a.k = b.k
  GROUP BY 1, 2)
SELECT s1, cand FROM (SELECT *, row_number() OVER (PARTITION BY s1 ORDER BY w DESC) AS rn FROM j)
WHERE rn <= {TOPK}
""", "address candidates")

run("CREATE OR REPLACE TABLE cand_all AS SELECT s1, cand FROM cand_name UNION SELECT s1, cand FROM cand_addr", "union")
run(f"""
CREATE OR REPLACE TABLE truth AS
SELECT source1_entity_id AS s1, unnest(string_split(matched_entity_ids, ',')) AS cand
FROM gt
WHERE matched_entity_ids IS NOT NULL AND matched_entity_ids <> ''
  AND source1_entity_id IN (SELECT entity_id FROM smp)
""", "truth")

show("blocking recall on the sample", """
SELECT count(*) AS true_links,
  round(avg((n.cand IS NOT NULL)::INT), 4) AS recall_name,
  round(avg((a.cand IS NOT NULL)::INT), 4) AS recall_addr,
  round(avg((u.cand IS NOT NULL)::INT), 4) AS recall_union
FROM truth t
LEFT JOIN cand_name n ON n.s1 = t.s1 AND n.cand = t.cand
LEFT JOIN cand_addr a ON a.s1 = t.s1 AND a.cand = t.cand
LEFT JOIN cand_all u ON u.s1 = t.s1 AND u.cand = t.cand
""")

show("recall by country", """
SELECT s.country, count(*) AS true_links, round(avg((u.cand IS NOT NULL)::INT), 4) AS recall_union
FROM truth t JOIN norm s ON s.entity_id = t.s1
LEFT JOIN cand_all u ON u.s1 = t.s1 AND u.cand = t.cand
GROUP BY 1
""")

show("candidates per S1 entity", f"""
SELECT (SELECT count(*) FROM cand_name) * 1.0 / {SAMPLE_N} AS name_only,
       (SELECT count(*) FROM cand_addr) * 1.0 / {SAMPLE_N} AS addr_only,
       (SELECT count(*) FROM cand_all) * 1.0 / {SAMPLE_N} AS union_all
""")
