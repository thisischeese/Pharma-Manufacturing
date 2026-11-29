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


def load_review_code():
    scope = {"__name__": "capa_review"}
    with patch("dotenv.load_dotenv"), patch.object(Path, "cwd", return_value=NOTEBOOK.parent):
        for cell_id, source in notebook_code_cells().items():
            if cell_id != "start-review":
                exec(compile(source, f"{NOTEBOOK}#{cell_id}", "exec"), scope)
    return scope


class ReviewTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.code = load_review_code()
        cls.addClassCleanup(cls.code["review_executor"].shutdown)

    def setUp(self):
        self.draft_panel = self.code["widgets"].VBox()
        self.panel = self.code["widgets"].VBox()
        self.model = Mock(side_effect=self.respond)
        self.enterContext(patch.dict(self.code, request_actions=self.model, retrieve_evidence=self.evidence))

    def start_review_task(self):
        return asyncio.create_task(self.code["review_capa"](self.draft_panel, self.panel, self.code["rca"]))

    @staticmethod
    def evidence(causes, report):
        return {key: [{"id": f"{key}-doc", "kind": "합성 SOP", "source": "example.md",
                       "scope": "금형·펀치", "applicability": "적용 범위 확인 필요",
                       "location": "3. 점검", "text": "교체 이력을 기록한다."}] for key in causes}

    def respond(self, schema, prompt, payload, rejected=None):
        attempt = self.model.call_count
        if schema is self.code["CapaDraft"]:
            actions = []
            for cause_id, hits in payload["원인별 검색 구절"].items():
                actions.append({"cause_id": cause_id, "ca": f"CA {attempt}", "pa": f"PA {attempt}",
                                "ca_basis": {"reason": "교체 이력 확인", "sentence_ids": [hits[0]["id"]]},
                                "pa_basis": {"reason": "RCA에 따른 제안", "sentence_ids": []}})
            return schema(actions=actions)
        self.assertIs(schema, self.code["ExamplePlans"])
        actions = [
            {"cause_id": item["cause_id"], "code": item["code"], "narrative": f"계획 {attempt}",
             "method": "", "scope": "", "period": "", "criterion": "",
             "execution_example": f"가상 실행 {attempt}", "observation_example": f"가상 관찰 {attempt}"}
            for item in payload
        ]
        return schema(actions=actions)

    async def wait_for_buttons(self, previous=None, *, panel=None):
        async with asyncio.timeout(5):
            while True:
                children = (self.panel if panel is None else panel).children
                if len(children) == 3 and children[-1] is not previous:
                    self.assertIsInstance(children[0], self.code["widgets"].Label)
                    self.assertIsInstance(children[-1], self.code["widgets"].HBox)
                    self.assertIsInstance(children[1], (self.code["widgets"].HTML, self.code["widgets"].Label))
                    self.assertEqual([button.description for button in children[-1].children], ["승인", "반려"])
                    return children[-1]
                await asyncio.sleep(0.01)

    async def test_one_cell_runs_both_stages_and_keeps_approved_draft(self):
        scope = dict(self.code, display=Mock())
        exec(notebook_code_cells()["start-review"], scope)
        first, second = scope["draft_panel"], scope["review_panel"]
        self.assertIsNot(first, second)
        scope["display"].assert_called_once_with(first, second)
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
        start_review = notebook_code_cells()["start-review"]
        scope = dict(self.code, display=Mock())
        exec(start_review, scope)
        first, second = scope["draft_panel"], scope["review_panel"]
        (await self.wait_for_buttons(panel=first)).children[0].click()
        stale = await self.wait_for_buttons(panel=second)
        pending = scope["review_task"]
        exec(start_review, scope)
        self.assertIs(scope["review_task"], pending)
        self.assertIs(scope["review_panel"].children[-1], stale)
        self.assertEqual(self.model.call_count, 2)
        scope["rca"] = dict(scope["rca"], batch="new")
        exec(start_review, scope)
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
        start = notebook_code_cells()["start-review"]
        scope = dict(self.code, display=Mock(), rca=dict(self.code["rca"], batch="first"))
        exec(start, scope)
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 3))
            first = scope["review_task"]
            exec(start, scope)
            self.assertIs(scope["review_task"], first)
            scope["rca"]["batch"] = "intermediate"
            exec(start, scope)
            intermediate = scope["review_task"]
            await asyncio.sleep(0)
            scope["rca"]["batch"] = "latest"
            exec(start, scope)
            with self.assertRaises(asyncio.CancelledError):
                await intermediate
            self.assertTrue(first.cancelled())
            self.assertEqual(batches, ["first"])
        finally:
            release.set()

        (await self.wait_for_buttons(panel=scope["draft_panel"])).children[0].click()
        (await self.wait_for_buttons(panel=scope["review_panel"])).children[0].click()
        await asyncio.wait_for(scope["review_task"], 5)
        self.assertEqual(batches, ["first", "latest"])
        self.assertEqual(self.model.call_count, 3)

    async def test_examples_regenerate_only_rejected_stage_then_approve(self):
        run = self.start_review_task()
        first = await self.wait_for_buttons(panel=self.draft_panel)
        first.children[1].click()
        revised = await self.wait_for_buttons(first, panel=self.draft_panel)
        revised.children[0].click()
        example = await self.wait_for_buttons()
        self.assertIn("가상 예시", self.panel.children[0].value)
        self.assertIn("가상 실행 3", self.panel.children[1].value)
        example.children[1].click()
        example.children[0].click()
        replacement = await self.wait_for_buttons(example)
        self.assertIn("가상 관찰 4", self.panel.children[1].value)
        replacement.children[0].click()
        result = await asyncio.wait_for(run, 5)
        calls = self.model.call_args_list
        self.assertEqual([call.args[0].__name__ for call in calls],
                         ["CapaDraft", "CapaDraft", "ExamplePlans", "ExamplePlans"])
        self.assertEqual(set(calls[1].args[3]["CA 초안"]), {"CA 1"})
        self.assertEqual(calls[2].args[2], calls[3].args[2])
        self.assertEqual(set(calls[3].args[3]["실행 내용 예시"]), {"가상 실행 3"})
        self.assertEqual(set(result["승인 조치"]), {"CA 2", "PA 2"})
        self.assertEqual(set(result["관찰 결과 예시"]), {"가상 관찰 4"})
        self.assertEqual(set(result["기록 구분"]), {"가상 예시"})
        self.assertNotIn("예시 적합성 판정", result)
        self.assertEqual(list(zip(result["원인 ID"], result["조치 코드"])),
                         [("R1", "CA"), ("R1", "PA"), ("R2", "CA"), ("R2", "PA")])
        self.assertEqual(self.panel.children[0].value, "검토 완료 · 실행 계획과 가상 예시 승인")

    async def test_plan_generation_retry_keeps_approved_draft(self):
        def fail_first_plan(schema, prompt, payload, rejected=None):
            if self.model.call_count == 2:
                raise RuntimeError("계획 생성 실패")
            return self.respond(schema, prompt, payload)

        self.model.side_effect = fail_first_plan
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
        self.model.side_effect = [RuntimeError("연결 실패"), self.code["CapaDraft"](actions=[
            {"cause_id": "R1", "ca": "시정", "pa": "예방",
             "ca_basis": {"reason": "시정 근거", "sentence_ids": []},
             "pa_basis": {"reason": "예방 근거", "sentence_ids": []}}])]
        report = {"rc_verdict": [self.code["rca"]["rc_verdict"][0]]}
        run = asyncio.create_task(self.code["review_stage"](
            self.panel, "초안", lambda rejected: self.code["generate_capa_draft"](report, rejected=rejected)
        ))
        failed = await self.wait_for_buttons()
        self.assertTrue(failed.children[0].disabled)
        self.assertIn("연결 실패", self.panel.children[1].value)
        failed.children[1].click()
        recovered = await self.wait_for_buttons(failed)
        recovered.children[0].click()
        result = await asyncio.wait_for(run, 5)
        self.assertEqual(list(result["원인 ID"]), ["R1"])

    async def test_no_adopted_cause_finishes_without_model_call(self):
        result = await self.code["review_capa"](self.draft_panel, self.panel, {"rc_verdict": []})
        self.assertTrue(result.empty)
        self.model.assert_not_called()
        self.assertEqual(self.draft_panel.children[0].value, "채택된 원인이 없습니다.")

    def test_adopted_verdict_and_basis_whitespace(self):
        cause = dict(self.code["rca"]["rc_verdict"][0], **{"RC 판정": " 채택 "})
        self.assertIn(cause["cause_id"], self.code["validated_causes"]({"rc_verdict": [cause]}))
        with self.assertRaises(ValueError):
            self.code["Basis"](reason="   ", sentence_ids=[])

    def test_citations_belong_to_the_cause_and_match_the_passage(self):
        report = self.code["rca"]
        draft = self.code["generate_capa_draft"](report)
        self.assertIn("example.md · 3. 점검", draft.iloc[0]["CA 생성 근거"])
        self.assertIn("직접 인용할 문서 근거 없음", draft.iloc[0]["PA 생성 근거"])
        self.assertEqual(draft.iloc[0]["RCA 검증 근거"], report["rc_verdict"][0]["검증 근거"])
        response = self.respond(*self.model.call_args.args)
        self.model.side_effect = None
        self.model.return_value = response
        for invalid in ["R2-doc", "교체"]:
            response.actions[0].ca_basis.sentence_ids = [invalid]
            with self.assertRaisesRegex(ValueError, "검색 원문"):
                self.code["generate_capa_draft"](report)

    async def test_invalid_citation_retries_the_draft_before_approval(self):
        def respond(schema, prompt, payload, rejected=None):
            response = self.respond(schema, prompt, payload, rejected)
            if self.model.call_count == 1:
                response.actions[0].ca_basis.sentence_ids = ["R2-doc"]
            return response

        self.model.side_effect = respond
        run = self.start_review_task()
        failed = await self.wait_for_buttons(panel=self.draft_panel)
        self.assertTrue(failed.children[0].disabled)
        self.assertIn("R2-doc", self.draft_panel.children[1].value)
        failed.children[0].click()
        self.assertFalse(run.done())
        failed.children[1].click()
        recovered = await self.wait_for_buttons(failed, panel=self.draft_panel)
        self.assertFalse(recovered.children[0].disabled)
        recovered.children[0].click()
        final_buttons = await self.wait_for_buttons()
        final_buttons.children[0].click()
        result = await asyncio.wait_for(run, 5)
        self.assertEqual(result["승인 조치"].tolist(), ["CA 2", "PA 2", "CA 2", "PA 2"])
        self.assertIn("교체 이력을 기록한다.", result.iloc[0]["생성 근거"])

    def test_unresolved_table_is_a_review_note_and_cannot_be_cited(self):
        def evidence(causes, report):
            hits = self.evidence(causes, report)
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
            reply = self.respond(*self.model.call_args.args)
            plans = self.code["describe_approved_actions"](draft)
            self.assertEqual(plans["원본 확인"].tolist(), [notice] * len(plans))
            reply.actions[0].ca_basis.sentence_ids = ["partial-table"]
            self.model.side_effect = None
            self.model.return_value = reply
            with self.assertRaisesRegex(ValueError, "R1 CA.*partial-table"):
                self.code["generate_capa_draft"](self.code["rca"])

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
                result = await asyncio.wait_for(self.code["review_capa"](self.draft_panel, self.panel, report), 5)
                self.assertIsNone(result)
                self.assertEqual(len(self.draft_panel.children), 1)
                self.assertIn(field, self.draft_panel.children[0].value)
                self.model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
