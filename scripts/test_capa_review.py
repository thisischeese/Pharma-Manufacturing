"""CAPA 검토 화면에서 승인·반려에 따른 단계 전환을 검증합니다."""

import asyncio
import json
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from capa_sources import ROOT


NOTEBOOK = ROOT / "notebooks" / "CAPA.ipynb"


def notebook_code_cells():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"}


def load_review_code(cells=None):
    if cells is None:
        cells = notebook_code_cells()
    scope = {"__name__": "capa_review"}
    with patch("dotenv.load_dotenv"), patch.object(Path, "cwd", return_value=NOTEBOOK.parent):
        for cell_id, source in cells.items():
            if cell_id != "start-review":
                exec(compile(source, f"{NOTEBOOK}#{cell_id}", "exec"), scope)
    return scope


class ReviewTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cells = notebook_code_cells()
        cls.code = load_review_code(cells)
        cls.code["rca"] = {"rc_verdict": [
            {"cause_id": "R1", "RC 판정": "채택", "근본원인 후보": "피더 교체 점검표에 정렬 확인 항목이 누락됨",
             "검증 근거": "교체 기록과 점검표 대조"},
            {"cause_id": "R2", "RC 판정": "채택", "근본원인 후보": "교대 인계 양식에 미해결 설비 이상 기록란이 없음",
             "검증 근거": "교대 인계 양식 확인"},
        ]}
        cls.start_review_cell = compile(cells["start-review"], f"{NOTEBOOK}#start-review", "exec")
        cls.addClassCleanup(cls.code["review_executor"].shutdown)

    def setUp(self):
        self.draft_panel = self.code["widgets"].VBox()
        self.panel = self.code["widgets"].VBox()
        self.request_actions = self.code["request_actions"]
        self.model = Mock(side_effect=self.respond)
        self.effectiveness_search = Mock(side_effect=self.evidence)
        self.enterContext(patch.dict(self.code, request_actions=self.model, retrieve_evidence=self.evidence,
                                     retrieve_effectiveness_evidence=self.effectiveness_search,
                                     verify_action_support=lambda items: dict.fromkeys(items, True)))

    def start_review_task(self):
        return asyncio.create_task(self.code["review_capa"](self.draft_panel, self.panel, self.code["rca"]))

    def start_notebook_review(self, *, batch=None):
        scope = dict(self.code, display=Mock())
        if batch is not None:
            scope["rca"] = dict(scope["rca"], batch=batch)
        exec(self.start_review_cell, scope)
        return scope

    @staticmethod
    def evidence(causes):
        return {key: [{"id": f"{key}-doc", "kind": "합성 SOP", "source": "example.md",
                       "scope": "금형·펀치",
                       "location": "3. 점검", "text": "교체 이력을 기록한다."}] for key in causes}

    def respond(self, schema, prompt, payload, rejected=None):
        attempt = self.model.call_count
        if schema is self.code["CapaDraft"]:
            actions = []
            for cause_id, hits in payload["원인별 검색 구절"].items():
                actions.append({"cause_id": cause_id, "ca": f"CA {attempt}", "pa": f"PA {attempt}",
                                "ca_basis": {"reason": "교체 이력 확인", "sentence_ids": [hits[0]["id"]] if hits else []},
                                "pa_basis": {"reason": "교체 이력 확인", "sentence_ids": [hits[0]["id"]] if hits else []}})
            return schema(actions=actions)
        self.assertIs(schema, self.code["ExamplePlans"])
        actions = [
            {"cause_id": item["cause_id"], "code": item["code"], "narrative": f"계획 {attempt}",
             "method": "후속 점검표에 정렬 확인값이 기록됨", "scope": "후속 교체 작업", "period": "4주",
             "criterion_sentence_ids": [hit["인용 ID"] for hit in item["평가용 검색 구절"][:1]],
             "observed_count": 10, "met_count": 10 if item["code"] == "CA" else 9,
             "execution_example": f"가상 실행 {attempt}", "observation_example": f"가상 관찰 {attempt}"}
            for item in payload
        ]
        return schema(actions=actions)

    def fail_model_call(self, call_number, message):
        def respond(*args):
            if self.model.call_count == call_number:
                raise RuntimeError(message)
            return self.respond(*args)

        self.model.side_effect = respond

    def use_invalid_citation(self, passage_id):
        def respond(*args):
            draft = self.respond(*args)
            draft.actions[0].ca_basis.sentence_ids = [passage_id]
            return draft

        self.model.side_effect = respond

    async def wait_for_buttons(self, previous=None, *, panel=None):
        if panel is None:
            panel = self.panel
        widgets = self.code["widgets"]
        async with asyncio.timeout(5):
            while True:
                children = panel.children
                if len(children) == 3 and children[-1] is not previous:
                    status, content, buttons = children
                    self.assertIsInstance(status, widgets.Label)
                    self.assertIsInstance(content, (widgets.HTML, widgets.Label))
                    self.assertIsInstance(buttons, widgets.HBox)
                    approve, reject = buttons.children
                    self.assertEqual(approve.description, "승인")
                    self.assertEqual(reject.description, "다시 시도" if approve.disabled else "반려")
                    return buttons
                await asyncio.sleep(0.01)

    async def approve_both_stages(self, scope):
        for panel in (scope["draft_panel"], scope["review_panel"]):
            buttons = await self.wait_for_buttons(panel=panel)
            buttons.children[0].click()
        await asyncio.wait_for(scope["review_task"], 5)

    async def test_one_cell_runs_both_stages_and_keeps_approved_draft(self):
        scope = self.start_notebook_review()
        first, second = scope["draft_panel"], scope["review_panel"]
        self.assertIsNot(first, second)
        scope["display"].assert_called_once_with(scope["review_view"])
        self.assertEqual(scope["review_view"].children, (first, second))
        buttons = await self.wait_for_buttons(panel=first)
        self.assertFalse(second.children)
        self.assertEqual(self.model.call_count, 1)
        buttons.children[0].click()
        actions = await self.wait_for_buttons(panel=second)
        self.assertIn("1차 승인 완료", first.children[0].value)
        approved_html = first.children[1].value
        actions.children[1].click()
        retry = await self.wait_for_buttons(actions, panel=second)
        retry.children[0].click()
        result = await asyncio.wait_for(scope["review_task"], 5)
        self.assertEqual(set(result["관찰 결과 예시"]), {"가상 관찰 3"})
        self.assertEqual(first.children[1].value, approved_html)
        self.assertIn("검토 완료", second.children[0].value)
        self.assertEqual(self.model.call_count, 3)

    async def test_rerun_reuses_pending_decision_until_input_changes(self):
        scope = self.start_notebook_review()
        first, second = scope["draft_panel"], scope["review_panel"]
        (await self.wait_for_buttons(panel=first)).children[0].click()
        stale = await self.wait_for_buttons(panel=second)
        pending = scope["review_task"]
        exec(self.start_review_cell, scope)
        self.assertIs(scope["review_task"], pending)
        self.assertIs(scope["review_panel"].children[-1], stale)
        self.assertEqual(self.model.call_count, 2)
        scope["rca"] = dict(scope["rca"], batch="new")
        exec(self.start_review_cell, scope)
        with self.assertRaises(asyncio.CancelledError):
            await pending
        stale.children[0].click()
        first, second = scope["draft_panel"], scope["review_panel"]
        buttons = await self.wait_for_buttons(panel=first)
        self.assertFalse(second.children)
        buttons.children[0].click()
        (await self.wait_for_buttons(panel=second)).children[0].click()
        result = await asyncio.wait_for(scope["review_task"], 5)
        self.assertEqual(set(result["승인 조치"]), {"CA 3", "PA 3"})

    async def test_reruns_during_generation_only_process_the_latest_changed_input(self):
        started, release = Event(), Event()
        batches = []

        def respond(schema, prompt, payload, rejected=None):
            if schema is self.code["CapaDraft"]:
                batches.append(payload["batch"])
                if payload["batch"] == "first":
                    started.set()
                    if not release.wait(5):
                        raise TimeoutError("초안 응답 대기 시간 초과")
            return self.respond(schema, prompt, payload, rejected)

        self.model.side_effect = respond
        scope = self.start_notebook_review(batch="first")
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 3))
            self.assertEqual(scope["draft_panel"].children[0].value, "CA·PA 초안 작성 중…")
            first = scope["review_task"]
            exec(self.start_review_cell, scope)
            self.assertIs(scope["review_task"], first)
            scope["rca"]["batch"] = "intermediate"
            exec(self.start_review_cell, scope)
            intermediate = scope["review_task"]
            await asyncio.sleep(0)
            scope["rca"]["batch"] = "latest"
            exec(self.start_review_cell, scope)
            with self.assertRaises(asyncio.CancelledError):
                await intermediate
            self.assertTrue(first.cancelled())
            self.assertEqual(batches, ["first"])
        finally:
            release.set()

        await self.approve_both_stages(scope)
        self.assertEqual(batches, ["first", "latest"])
        self.assertEqual(self.model.call_count, 3)

    async def test_changed_rca_during_search_only_sends_new_draft(self):
        started, release = Event(), Event()

        def search(causes):
            started.set()
            if not release.wait(5):
                raise TimeoutError("검색 대기 시간 초과")
            return self.evidence(causes)

        self.enterContext(patch.dict(self.code, retrieve_evidence=search))
        scope = self.start_notebook_review(batch="old")
        old = scope["review_task"]
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 3))
            self.assertEqual(scope["draft_panel"].children[0].value, "근거 검색 중…")
            scope["rca"] = dict(scope["rca"], batch="new")
            exec(self.start_review_cell, scope)
            with self.assertRaises(asyncio.CancelledError):
                await old
        finally:
            release.set()

        await self.approve_both_stages(scope)
        drafts = [call.args[2]["batch"] for call in self.model.call_args_list
                  if call.args[0] is self.code["CapaDraft"]]
        self.assertEqual(drafts, ["new"])

    async def test_examples_regenerate_only_rejected_stage_then_approve(self):
        search = Mock(side_effect=self.evidence)
        self.enterContext(patch.dict(self.code, retrieve_evidence=search))
        run = self.start_review_task()
        first = await self.wait_for_buttons(panel=self.draft_panel)
        first.children[1].click()
        revised = await self.wait_for_buttons(first, panel=self.draft_panel)
        revised.children[0].click()
        example = await self.wait_for_buttons()
        self.assertIn("유효성 평가 결과", self.panel.children[0].value)
        self.assertIn("판정 근거", self.panel.children[1].value)
        self.assertIn("가상 실행 3", self.panel.children[1].value)
        example.children[1].click()
        example.children[0].click()
        replacement = await self.wait_for_buttons(example)
        self.assertIn("가상 관찰 4", self.panel.children[1].value)
        replacement.children[0].click()
        result = await asyncio.wait_for(run, 5)
        search.assert_called_once()
        self.effectiveness_search.assert_called_once_with({
            ("R1", "CA"): "CA 2", ("R1", "PA"): "PA 2", ("R2", "CA"): "CA 2", ("R2", "PA"): "PA 2",
        })
        calls = self.model.call_args_list
        self.assertEqual([call.args[0].__name__ for call in calls],
                         ["CapaDraft", "CapaDraft", "ExamplePlans", "ExamplePlans"])
        self.assertEqual(set(calls[1].args[3]["CA 초안"]), {"CA 1"})
        self.assertEqual(calls[2].args[2], calls[3].args[2])
        rejected = calls[3].args[3]
        self.assertTrue(all({"승인 조치", "채택 원인"} <= row.keys() for row in calls[3].args[2]))
        display_only = {"생성 근거", "원본 확인", "평가 방법의 문서 근거", "평가 근거 원본 확인"}
        self.assertTrue(all(display_only.isdisjoint(row) for row in calls[3].args[2]))
        self.assertTrue(display_only <= set(result.columns))
        self.assertEqual(set(rejected.columns), set(result.columns) - display_only - {"승인 조치", "채택 원인"})
        self.assertEqual(set(rejected["실행 내용 예시"]), {"가상 실행 3"})
        self.assertEqual(set(result["승인 조치"]), {"CA 2", "PA 2"})
        self.assertEqual(set(result["관찰 결과 예시"]), {"가상 관찰 4"})
        self.assertEqual(set(result["기록 구분"]), {"가상 예시"})
        self.assertEqual(list(result["유효성 판정"]), ["유효", "미흡", "유효", "미흡"])
        self.assertIn("1건이 조건을 충족하지 못했습니다", result.iloc[1]["판정 근거"])
        self.assertEqual(list(zip(result["원인 ID"], result["조치 코드"])),
                         [("R1", "CA"), ("R1", "PA"), ("R2", "CA"), ("R2", "PA")])
        self.assertEqual(self.panel.children[0].value, "검토 완료 · 가상 수행 기록과 유효성 평가 결과 승인")

    async def test_effectiveness_citations_are_action_specific_and_retryable(self):
        def evidence(actions):
            hits = self.evidence(actions)
            ca_hits = hits[("R1", "CA")]
            ca_hits.append(dict(ca_hits[0], id="warned-table", warning="원본 표 확인 필요"))
            ca_hits[0]["clause_context"] = [{"id": "parent-only", "text": "설비 점검"}]
            hits[("R1", "PA")][0]["warning"] = "원본 표 확인 필요"
            return hits

        def respond(schema, prompt, payload, rejected=None):
            reply = self.respond(schema, prompt, payload, rejected)
            if schema is self.code["ExamplePlans"] and "직전 인용 오류" not in payload[0]:
                reply.actions[0].criterion_sentence_ids = [payload[2]["평가용 검색 구절"][0]["인용 ID"], "warned-table"]
            return reply

        self.effectiveness_search.side_effect = evidence
        self.model.side_effect = respond
        run = self.start_review_task()
        (await self.wait_for_buttons(panel=self.draft_panel)).children[0].click()
        failed = await self.wait_for_buttons()
        self.assertTrue(failed.children[0].disabled)
        message = self.panel.children[1].value
        self.assertIn("R1 시정조치(CA)의 평가 방법", message)
        self.assertIn("이 조치의 2차 평가용 검색 결과에 없습니다.", message)
        self.assertIn("warned-table · 인용 구절에 ‘원본 표 확인 필요’", message)
        self.assertIn("같은 검색 결과로 2차 평가안 전체를 다시 작성합니다. 1차 승인은 유지됩니다.", message)
        first_payload = self.model.call_args.args[2]
        candidate, = first_payload[0]["평가용 검색 구절"]
        self.assertEqual(candidate["상위 조항"], ["설비 점검"])
        self.assertEqual(candidate["원문"], "교체 이력을 기록한다.")
        self.assertEqual(first_payload[1]["평가용 검색 구절"], [])
        serialized = json.dumps(first_payload, ensure_ascii=False)
        for display_id in ("parent-only", "warned-table", "R1-doc"):
            self.assertNotIn(display_id, serialized)
        failed.children[1].click()
        (await self.wait_for_buttons(failed)).children[0].click()
        result = await asyncio.wait_for(run, 5)
        self.effectiveness_search.assert_called_once()
        retry_payload = self.model.call_args.args[2]
        self.assertEqual(retry_payload[1:], first_payload[1:])
        self.assertEqual(retry_payload[0], {**first_payload[0], "직전 인용 오류": [
            first_payload[2]["평가용 검색 구절"][0]["인용 ID"], "warned-table"],
            "허용 ID": [candidate["인용 ID"]]})
        self.assertIn("R1-doc", result.iloc[0]["생성 근거"])
        self.assertIn("교체 이력을 기록한다.", result.iloc[0]["평가 방법의 문서 근거"])
        self.assertIn("example.md · 3. 점검", result.iloc[0]["평가 방법의 문서 근거"])
        self.assertIn("직접 인용할 문서 근거 없음", result.iloc[1]["평가 방법의 문서 근거"])
        self.assertIn("원본 표 확인 필요", result.iloc[1]["평가 근거 원본 확인"])

    def test_incomplete_and_invalid_example_counts(self):
        draft = self.code["generate_capa_draft"](self.code["rca"])
        for observed, met, expected in [(0, 0, "판단 보류"), (8, 8, "판단 보류"), (8, 7, "미흡"), (8, 9, None)]:
            with self.subTest(observed=observed, met=met):
                def respond(*args):
                    reply = self.respond(*args)
                    reply.actions[0].observed_count = observed
                    reply.actions[0].met_count = met
                    return reply

                self.model.side_effect = respond
                if expected is None:
                    with self.assertRaisesRegex(ValueError, "R1 CA의 충족 건수"):
                        self.code["describe_approved_actions"](draft)
                else:
                    result = self.code["describe_approved_actions"](draft)
                    self.assertEqual(result.iloc[0]["유효성 판정"], expected)

    async def test_display_retry_reuses_generated_frame_until_rejected(self):
        render = Mock(side_effect=[RuntimeError("표시 오류"), "<p>기존 평가</p>", "<p>수정 평가</p>"])
        self.enterContext(patch.dict(self.code, render_effectiveness_review=render))
        run = self.start_review_task()
        (await self.wait_for_buttons(panel=self.draft_panel)).children[0].click()
        failed = await self.wait_for_buttons()
        self.assertTrue(failed.children[0].disabled)
        self.assertIn("표시 오류", self.panel.children[1].value)
        failed.children[1].click()
        recovered = await self.wait_for_buttons(failed)
        self.assertIs(render.call_args_list[0].args[0], render.call_args_list[1].args[0])
        self.assertEqual(self.model.call_count, 2)
        recovered.children[1].click()
        (await self.wait_for_buttons(recovered)).children[0].click()
        result = await asyncio.wait_for(run, 5)
        self.assertEqual(self.model.call_count, 3)
        self.effectiveness_search.assert_called_once()
        self.assertEqual(set(result["관찰 결과 예시"]), {"가상 관찰 3"})

    async def test_plan_generation_retry_keeps_approved_draft(self):
        self.fail_model_call(2, "계획 생성 실패")
        run = self.start_review_task()
        first = await self.wait_for_buttons(panel=self.draft_panel)
        first.children[0].click()
        failed = await self.wait_for_buttons()
        self.assertTrue(failed.children[0].disabled)
        failed.children[1].click()
        recovered = await self.wait_for_buttons(failed)
        recovered.children[0].click()
        result = await asyncio.wait_for(run, 5)
        self.assertEqual(set(result["승인 조치"]), {"CA 1", "PA 1"})
        self.assertEqual(self.model.call_args_list[1], self.model.call_args_list[2])

    async def test_failed_generation_can_retry(self):
        self.fail_model_call(1, "연결 실패")
        report = {"rc_verdict": [self.code["rca"]["rc_verdict"][0]]}
        run = asyncio.create_task(self.code["review_stage"](
            self.panel, "초안", lambda rejected: self.code["generate_capa_draft"](report, rejected=rejected),
            self.code["widgets"].Label(), "초안 작성 중…",
        ))
        failed = await self.wait_for_buttons()
        self.assertTrue(failed.children[0].disabled)
        self.assertIn("연결 실패", self.panel.children[1].value)
        failed.children[1].click()
        recovered = await self.wait_for_buttons(failed)
        recovered.children[0].click()
        result = await asyncio.wait_for(run, 5)
        self.assertEqual(list(result["원인 ID"]), ["R1"])
        self.assertEqual(self.model.call_args_list[0], self.model.call_args_list[1])

    async def test_no_adopted_cause_finishes_without_model_call(self):
        report = {"rc_verdict": []}
        with patch.dict(self.code, retrieve_evidence=Mock(side_effect=AssertionError("unexpected search"))):
            direct = self.code["generate_capa_draft"](report)
            result = await self.code["review_capa"](self.draft_panel, self.panel, report)
        self.assertTrue(result.empty)
        self.assertTrue(result.equals(direct))
        self.model.assert_not_called()
        self.assertEqual(self.draft_panel.children[0].value, "채택된 원인이 없습니다.")

    def test_adopted_verdict_and_basis_whitespace(self):
        cause = dict(self.code["rca"]["rc_verdict"][0], **{"RC 판정": " 채택 "})
        self.assertIn(cause["cause_id"], self.code["validated_causes"]({"rc_verdict": [cause]}))
        with self.assertRaises(ValueError):
            self.code["Basis"](reason="   ", sentence_ids=[])

    def test_duplicate_approved_cause_ids_stop_before_plan_request(self):
        row = {"원인 ID": "R1", "채택 원인": "원인", "CA 초안": "시정 A", "PA 초안": "예방 A", "RCA 검증 근거": "기록"}
        draft = self.code["pd"].DataFrame([row, {**row, "CA 초안": "시정 B", "PA 초안": "예방 B"}])
        with self.assertRaisesRegex(ValueError, "중복"):
            self.code["describe_approved_actions"](draft)
        self.model.assert_not_called()

    def test_paper_can_support_context_but_cannot_be_a_direct_citation(self):
        doc, = self.evidence(["R1"])["R1"]
        paper = dict(doc, id="PMID-1", kind="논문 요약", heading="연구 제목",
                     text="연구 요약", location="https://pubmed.ncbi.nlm.nih.gov/1/")
        sources = {item["id"]: item for item in (doc, paper)}
        for code in ("CA", "PA"):
            basis = self.code["Basis"](reason="이력 확인", sentence_ids=[doc["id"]], reference_ids=[paper["id"]])
            output = self.code["format_basis"](basis, sources, "R1", code)
            for value in (paper["heading"], paper["text"], paper["location"]):
                self.assertIn(value, output)
            for field in ("sentence_ids", "criterion_sentence_ids"):
                with self.assertRaises(self.code["CitationValidationError"]) as error:
                    self.code["citation_lines"]([paper["id"]], sources, "R1", code, "조치", field, "", {})
                self.assertEqual(error.exception.feedback["허용 ID"], [doc["id"]])
                self.assertIn("참고자료로만", str(error.exception))

    def test_pa_reference_alone_holds_pa_but_keeps_supported_ca(self):
        def respond(*args):
            draft = self.respond(*args)
            for action in draft.actions:
                action.pa_basis.reference_ids = action.pa_basis.sentence_ids
                action.pa_basis.sentence_ids = []
            return draft

        self.model.side_effect = respond
        draft = self.code["generate_capa_draft"](self.code["rca"])
        self.assertEqual(set(draft["PA 초안"]), {"제안 보류"})
        actions, _ = self.code["prepare_effectiveness_request"](draft)
        self.assertEqual(set(actions), {("R1", "CA"), ("R2", "CA")})

    def test_citations_belong_to_the_cause_and_match_the_passage(self):
        report = self.code["rca"]
        draft = self.code["generate_capa_draft"](report)
        self.assertIn("example.md · 3. 점검", draft.iloc[0]["CA 생성 근거"])
        self.assertIn("example.md · 3. 점검", draft.iloc[0]["PA 생성 근거"])
        self.assertEqual(draft.iloc[0]["RCA 검증 근거"], report["rc_verdict"][0]["검증 근거"])
        for invalid in ["R2-doc", "교체"]:
            self.use_invalid_citation(invalid)
            with self.assertRaisesRegex(ValueError, "검색 원문"):
                self.code["generate_capa_draft"](report)

    async def test_invalid_citation_retries_the_draft_before_approval(self):
        def evidence(causes):
            hits = self.evidence(causes)
            parent = {"id": "KGMP-p149-s20", "location": "PDF 149쪽",
                      "warning": "쪽 경계 원문 확인 필요 (PDF 149쪽 · PDF 150쪽)"}
            hits["R1"].append(dict(hits["R1"][0], id="KGMP-p150-s15", clause_context=[parent]))
            return hits

        def invoke(messages, *, config):
            prompt, payload = messages[0][1], json.loads(messages[1][1])
            schema = self.code[config["run_name"]]
            response = self.model(schema, prompt, payload)
            if schema is self.code["CapaDraft"]:
                feedback = payload.get("직전 인용 오류")
                response.actions[0].ca_basis.sentence_ids = [] if feedback else ["R2-doc", "KGMP-p150-s15"]
            return response

        chat_model = Mock()
        invoke_model = chat_model.return_value.with_structured_output.return_value.invoke
        invoke_model.side_effect = invoke
        self.enterContext(patch.dict(self.code, ChatOpenAI=chat_model, request_actions=self.request_actions,
                                     retrieve_evidence=evidence))
        run = self.start_review_task()
        failed = await self.wait_for_buttons(panel=self.draft_panel)
        self.assertTrue(failed.children[0].disabled)
        message = self.draft_panel.children[1].value
        self.assertIn("R2-doc · R1의 검색 결과에 이 ID의 구절이 없습니다.", message)
        self.assertIn("KGMP-p150-s15 · 상위 항목 KGMP-p149-s20에 ‘쪽 경계 원문 확인 필요 (PDF 149쪽 · PDF 150쪽)’", message)
        self.assertIn("다시 시도하면 해당 단계의 인용을 다시 검토합니다", message)
        failed.children[0].click()
        self.assertFalse(run.done())
        failed.children[1].click()
        recovered = await self.wait_for_buttons(failed, panel=self.draft_panel)
        first, second = [call.args[0] for call in invoke_model.call_args_list]
        original = json.loads(first[1][1])
        self.assertEqual([hit["id"] for hit in original["원인별 검색 구절"]["R1"]], ["R1-doc"])
        self.assertNotIn("직전 인용 오류", original)
        retry = json.loads(second[1][1])
        self.assertEqual(retry.pop("직전 인용 오류"), {
            "원인 ID": "R1", "조치 코드": "CA", "조치안": "CA 1", "필드": "sentence_ids",
            "잘못 쓴 ID": ["R2-doc", "KGMP-p150-s15"], "허용 ID": ["R1-doc"],
        })
        self.assertEqual(retry, original)
        self.assertIn("빈 목록", second[0][1])
        self.assertFalse(recovered.children[0].disabled)
        recovered.children[0].click()
        final_buttons = await self.wait_for_buttons()
        final_buttons.children[0].click()
        result = await asyncio.wait_for(run, 5)
        self.assertEqual(result["승인 조치"].tolist(), ["PA 2", "CA 2", "PA 2"])

    def test_unresolved_table_is_a_review_note_and_cannot_be_cited(self):
        def evidence(causes):
            hits = self.evidence(causes)
            for items in hits.values():
                items.append({"id": "partial-table", "source": "KGMP.pdf", "location": "PDF 21쪽",
                              "kind": "KGMP", "text": "원본 표 확인 필요", "warning": "원본 표 확인 필요"})
                items.append(dict(items[-1], id="second-row-on-same-page"))
            return hits

        with patch.dict(self.code, retrieve_evidence=evidence):
            draft = self.code["generate_capa_draft"](self.code["rca"])
            notice = "원본 표 확인 필요 · KGMP.pdf · PDF 21쪽"
            self.assertEqual(draft.iloc[0]["원본 확인"], notice)
            self.assertNotIn(notice, draft.iloc[0]["CA 생성 근거"])
            plans = self.code["describe_approved_actions"](draft)
            self.assertEqual(plans["원본 확인"].tolist(), [notice] * len(plans))
            self.use_invalid_citation("partial-table")
            with self.assertRaisesRegex(ValueError, "R1 CA.*partial-table · 인용 구절에 ‘원본 표 확인 필요’"):
                self.code["generate_capa_draft"](self.code["rca"])

    def test_only_warned_evidence_holds_both_actions(self):
        def search(causes):
            return {key: [dict(hit, warning="원본 표 확인 필요") for hit in hits]
                    for key, hits in self.evidence(causes).items()}

        with patch.dict(self.code, retrieve_evidence=search):
            draft = self.code["generate_capa_draft"](self.code["rca"])
        candidates = self.model.call_args.args[2]["원인별 검색 구절"]
        self.assertEqual(candidates, {"R1": [], "R2": []})
        for row in draft.to_dict(orient="records"):
            self.assertIn("원본 표 확인 필요", row["원본 확인"])
            self.assertEqual(row["CA 초안"], "제안 보류")
            self.assertEqual(row["PA 초안"], "제안 보류")
        self.assertTrue(self.code["describe_approved_actions"](draft).empty)
        self.effectiveness_search.assert_not_called()

    async def test_citation_retry_preserves_rejected_draft_until_next_rejection(self):
        def respond(*args):
            result = self.respond(*args)
            if self.model.call_count == 2:
                result.actions[0].ca_basis.sentence_ids = ["R2-doc"]
            return result

        self.model.side_effect = respond
        run = self.start_review_task()
        first = await self.wait_for_buttons(panel=self.draft_panel)
        first.children[1].click()
        failed = await self.wait_for_buttons(first, panel=self.draft_panel)
        self.assertTrue(failed.children[0].disabled)
        failed.children[1].click()
        repaired = await self.wait_for_buttons(failed, panel=self.draft_panel)
        _, _, payload, rejected = self.model.call_args.args
        self.assertEqual(payload["직전 인용 오류"]["잘못 쓴 ID"], ["R2-doc"])
        self.assertEqual(set(rejected["CA 초안"]), {"CA 1"})
        repaired.children[1].click()
        revised = await self.wait_for_buttons(repaired, panel=self.draft_panel)
        _, _, payload, rejected = self.model.call_args.args
        self.assertNotIn("직전 인용 오류", payload)
        self.assertEqual(set(rejected["CA 초안"]), {"CA 3"})
        revised.children[0].click()
        (await self.wait_for_buttons()).children[0].click()
        await asyncio.wait_for(run, 5)

    async def test_invalid_rca_names_the_field_and_finishes_without_buttons(self):
        cause = self.code["rca"]["rc_verdict"][0]
        cases = [
            ({}, "rc_verdict"),
            ({"rc_verdict": [None]}, "1행"),
            ({"rc_verdict": [{}]}, "RC 판정"),
            ({"rc_verdict": [{"RC 판정": "채택"}]}, "cause_id"),
            ({"rc_verdict": [dict(cause, **{"근본원인 후보": " "})]}, "근본원인 후보"),
            ({"rc_verdict": [cause, cause.copy()]}, "2행의 cause_id 'R1'"),
            ({"rc_verdict": [cause], "metrics": {object()}}, "JSON"),
        ]
        for report, field in cases:
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, field):
                    self.code["generate_capa_draft"](report)
                result = await asyncio.wait_for(self.code["review_capa"](self.draft_panel, self.panel, report), 5)
                self.assertIsNone(result)
                self.assertEqual(len(self.draft_panel.children), 1)
                self.assertIn(field, self.draft_panel.children[0].value)
                self.model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
