import duckdb

con = duckdb.connect("dataset/er.duckdb")


def load(name, path):
    con.sql(f"""
        CREATE OR REPLACE TABLE {name} AS
        SELECT * FROM read_csv('{path}', delim='\\t', header=true,
                               quote='', escape='', all_varchar=true)
    """)


def show(title, sql):
    print("\n==", title)
    print(con.sql(sql).df().to_string(index=False))


for split in ["train", "test"]:
    for i in (1, 2, 3):
        load(f"{split}_s{i}", f"dataset/{split}/{split}_source{i}.tsv")
load("gt", "dataset/train/train_ground_truth.tsv")

show("row counts (should be wc -l minus 1)", " UNION ALL ".join(
    f"SELECT '{t}' AS tbl, count(*) AS n FROM {t}"
    for t in ["train_s1", "train_s2", "train_s3", "test_s1", "test_s2", "test_s3", "gt"]))

for split in ["train", "test"]:
    for i in (1, 2, 3):
        show(f"{split}_s{i}: rows per country",
             f"SELECT country, count(*) AS n FROM {split}_s{i} GROUP BY 1 ORDER BY 2 DESC LIMIT 10")

show("matches per S1 entity: (n from S2, n from S3)", """
    WITH c AS (
      SELECT CAST((length(coalesce(matched_entity_ids,'')) -
                   length(replace(coalesce(matched_entity_ids,''),'S2-',''))) / 3 AS INTEGER) AS n2,
             CAST((length(coalesce(matched_entity_ids,'')) -
                   length(replace(coalesce(matched_entity_ids,''),'S3-',''))) / 3 AS INTEGER) AS n3
      FROM gt)
    SELECT n2, n3, count(*) AS entities FROM c GROUP BY 1, 2 ORDER BY 3 DESC LIMIT 15
""")

show("are S2/S3 records reused across S1 entities? (links vs distinct records)", """
    WITH m AS (
      SELECT unnest(string_split(matched_entity_ids, ',')) AS eid
      FROM gt WHERE matched_entity_ids IS NOT NULL AND matched_entity_ids <> '')
    SELECT substr(eid, 1, 3) AS src, count(*) AS links, count(DISTINCT eid) AS distinct_records
    FROM m GROUP BY 1
""")

print("\n== 3 random examples (S1 record, then its matches)")
rows = con.sql("""
    SELECT * FROM gt
    WHERE matched_entity_ids LIKE '%S2-%' AND matched_entity_ids LIKE '%S3-%'
    ORDER BY random() LIMIT 3
""").fetchall()
for s1id, ms in rows:
    r = con.sql(f"SELECT business_name, business_address, country FROM train_s1 WHERE entity_id='{s1id}'").fetchone()
    print("\nS1", s1id, r)
    for mid in ms.split(","):
        t = "train_s2" if mid.startswith("S2-") else "train_s3"
        r = con.sql(f"SELECT business_name, business_address, country FROM {t} WHERE entity_id='{mid}'").fetchone()
        print("  ", mid, r)
