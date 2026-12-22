"""Assert the consumer-facing SQLite contract independently of storage internals."""

from contextlib import closing

from fit.telemetry import storage

EXPECTED = {
    "projects": "id name root_path created_at metadata_json",
    "artifacts": "id project_id kind name path sha256 parent_ids_json stats_json created_at",
    "runs": "id project_id name mode model_preset language_preset status parent_checkpoint_id device pid config_yaml env_json git_diff started_at updated_at finished_at",
    "metrics_scalar": "run_id step tokens_seen wall_time_s key value",
    "metrics_layer": "run_id step layer_idx key value",
    "metrics_matrix": "run_id step key rows cols blob_f32",
    "eval_samples": "run_id step prompt_id lang prompt_text greedy_output sampled_output token_logprobs_json created_at",
    "eval_benchmarks": "run_id step benchmark_name lang metric_name value details_json",
    "incidents": "id run_id step tokens_seen kind severity loss_value ema_loss z_score batch_manifest_json decoded_docs_json layer_anomalies_json profiler_trace_path action_taken created_at",
    "checkpoints": "id run_id parent_id step tokens_seen phase path val_bpb_json disk_bytes is_milestone created_at",
}


def test_wal_contract_and_reopening(tmp_path):
    path = tmp_path / "fit.db"
    assert len(EXPECTED) == 10
    with closing(storage.connect(path)) as db, closing(storage.connect(path)) as reader:
        for connection in (db, reader):
            for pragma, value in (
                ("journal_mode", "wal"),
                ("synchronous", 1),
                ("busy_timeout", 10000),
            ):
                assert connection.execute(f"PRAGMA {pragma}").fetchone()[0] == value
        for name, columns in EXPECTED.items():
            found = [row[1] for row in db.execute(f"PRAGMA table_info({name})")]
            assert found == columns.split(), name
        for table, keys in (
            ("metrics_scalar", ["run_id", "key", "step"]),
            ("metrics_layer", ["run_id", "key", "step", "layer_idx"]),
        ):
            indexes = db.execute(f"PRAGMA index_list({table})").fetchall()
            assert any(
                [col[2] for col in db.execute(f"PRAGMA index_info('{index[1]}')")] == keys
                for index in indexes
            )
        db.execute("BEGIN IMMEDIATE")
        db.execute("INSERT INTO projects VALUES('p','test','.',CURRENT_TIMESTAMP,'{}')")
        assert reader.execute("SELECT COUNT(*) FROM projects").fetchone()[0] == 0
        db.commit()
        assert reader.execute("SELECT COUNT(*) FROM projects").fetchone()[0] == 1


def test_downsampling_reads_one_snapshot_when_writer_advances(tmp_path):
    path = tmp_path / "fit.db"
    with closing(storage.connect(path)) as writer, closing(storage.connect(path)) as reader:

        def append(start, end):
            with writer:
                writer.executemany(
                    "INSERT INTO metrics_scalar VALUES('r', ?, ?, ?, 'loss', ?)",
                    ((i, 2048 * i, i / 10, i / 100) for i in range(start, end)),
                )

        append(0, 1000)

        def during_scan(statement):
            if "SELECT step, tokens_seen, wall_time_s, value" in statement:
                reader.set_trace_callback(None)
                append(1000, 1200)

        reader.set_trace_callback(during_scan)
        history = storage.query_scalar_metrics(reader, "r", "loss", max_points=40)
        assert history[-1].step == 999
        assert not reader.in_transaction
        assert storage.query_scalar_metrics(reader, "r", "loss", max_points=40)[-1].step == 1199
