-- Which clues each Message Batch contains, so a clue already in an uncollected batch is
-- not submitted again (it is still untagged until the batch is collected).
-- No foreign key to tag_batches: collect updates tag_batches rows (see 006 on DuckDB).
CREATE TABLE tag_batch_items (
    batch_id VARCHAR NOT NULL,
    clue_id  INTEGER NOT NULL,
    PRIMARY KEY (batch_id, clue_id)
);
