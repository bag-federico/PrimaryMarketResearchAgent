.PHONY: test-whatsapp-unit test-whatsapp-e2e test-all move-reports

## Move interview_report_*.md files from project root to data/reports/
move-reports:
	@mkdir -p data/reports
	@find . -maxdepth 1 -name "interview_report_*.md" -exec mv {} data/reports/ \; 2>/dev/null || true
	@echo "Reports moved to data/reports/"

## Run WhatsApp unit tests (40b + 40c) — fast, no LM Studio needed
test-whatsapp-unit:
	python3 -m pytest tests/test_whatsapp_40b.py tests/test_whatsapp_40c.py -q --timeout=60

## Run WhatsApp E2E scenario suite (40f) — zero Twilio dependency, deterministic
test-whatsapp-e2e:
	python3 -m pytest tests/test_whatsapp_40f.py -v --timeout=60

## Run all WhatsApp tests (unit + E2E + persistence)
test-whatsapp:
	python3 -m pytest tests/test_persistence.py tests/test_whatsapp_40b.py tests/test_whatsapp_40c.py tests/test_whatsapp_40f.py -q --timeout=60

## Run Phase 41 analysis tests
test-analysis-41:
	python3 -m pytest tests/test_analysis_41a.py tests/test_analysis_41b.py tests/test_analysis_41c.py tests/test_analysis_41d.py tests/test_analysis_41e.py tests/test_analysis_41f.py -q --timeout=120

## Run Phase 42 longitudinal tracking tests
test-analysis-42:
	python3 -m pytest tests/test_analysis_42a.py tests/test_analysis_42b.py tests/test_analysis_42c.py tests/test_analysis_42d.py tests/test_analysis_42e.py tests/test_analysis_42f.py -q --timeout=120

## Run all analysis tests (41 + 42)
test-analysis:
	python3 -m pytest tests/test_analysis_41a.py tests/test_analysis_41b.py tests/test_analysis_41c.py tests/test_analysis_41d.py tests/test_analysis_41e.py tests/test_analysis_41f.py tests/test_analysis_42a.py tests/test_analysis_42b.py tests/test_analysis_42c.py tests/test_analysis_42d.py tests/test_analysis_42e.py tests/test_analysis_42f.py -q --timeout=120

## Run the full test suite (excludes LiveKit layers 2–4 which need a running LiveKit server)
test-all:
	python3 -m pytest tests/test_persistence.py tests/test_evaluator.py tests/test_graph.py tests/test_interview_flow.py tests/test_voice_interface.py tests/test_whatsapp_40b.py tests/test_whatsapp_40c.py tests/test_whatsapp_40f.py tests/test_analysis_41a.py tests/test_analysis_41b.py tests/test_analysis_41c.py tests/test_analysis_41d.py tests/test_analysis_41e.py tests/test_analysis_41f.py tests/test_analysis_42a.py tests/test_analysis_42b.py tests/test_analysis_42c.py tests/test_analysis_42d.py tests/test_analysis_42e.py tests/test_analysis_42f.py -q --timeout=120
