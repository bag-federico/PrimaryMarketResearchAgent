.PHONY: test-whatsapp-unit test-whatsapp-e2e test-all

## Run WhatsApp unit tests (40b + 40c) — fast, no LM Studio needed
test-whatsapp-unit:
	python3 -m pytest tests/test_whatsapp_40b.py tests/test_whatsapp_40c.py -q --timeout=60

## Run WhatsApp E2E scenario suite (40f) — zero Twilio dependency, deterministic
test-whatsapp-e2e:
	python3 -m pytest tests/test_whatsapp_40f.py -v --timeout=60

## Run all WhatsApp tests (unit + E2E + persistence)
test-whatsapp:
	python3 -m pytest tests/test_persistence.py tests/test_whatsapp_40b.py tests/test_whatsapp_40c.py tests/test_whatsapp_40f.py -q --timeout=60

## Run the full test suite (excludes LiveKit layers 2–4 which need a running LiveKit server)
test-all:
	python3 -m pytest tests/test_persistence.py tests/test_evaluator.py tests/test_graph.py tests/test_interview_flow.py tests/test_voice_interface.py tests/test_whatsapp_40b.py tests/test_whatsapp_40c.py tests/test_whatsapp_40f.py -q --timeout=90
