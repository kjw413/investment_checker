"""투자실적 검증 회귀 테스트."""
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from investment_validator import ActualFileHandler, Config, DataNormalizer, InvestmentValidator


class ParentCodeTests(unittest.TestCase):
    def test_split_investment_uses_only_a_valid_parent_code(self):
        config = Config()
        handler = ActualFileHandler(config, DataNormalizer(config))
        cases = [
            ("AS000", "AS000"),
            ("AS150", "AS150"),
            ("AS151", ""),
            ("AS358", ""),
            ("AS50", ""),
            ("", "AS093"),
        ]
        for parent_code, expected in cases:
            with self.subTest(parent_code=parent_code):
                rows = pd.DataFrame({
                    "공장": ["남양주", "", ""],
                    "부서": ["공무팀", "", ""],
                    "투자명": ["이전 투자", "현재 투자" if parent_code else "소계", "└ 세부 투자"],
                    "코드_원본(자코드)": ["AS093", parent_code, "AS359"],
                    "부서코드_원본": ["6129", "6129", "6129"],
                    "유형_원본(계정코드)": ["", "", ""],
                    "자본적": [0, 0, 100],
                    "수익적": [0, 0, 0],
                })
                targets = handler._filter_targets(handler._normalize_actual_data(rows))
                self.assertEqual(targets["자코드"].tolist(), ["AS359"])
                self.assertEqual(targets["모코드_산출"].tolist(), [expected])


class AccountClassificationTests(unittest.TestCase):
    def setUp(self):
        config = Config()
        self.handler = ActualFileHandler(config, DataNormalizer(config))

    @staticmethod
    def row(**overrides):
        row = {
            "공장": "남양주", "부서(팀)": "공무팀", "투자명": "테스트 투자",
            "투자코드부서": "6129", "투자코드유형": "955701", "투자코드코드": "AS093",
            "계획금액자본적": 100, "계획금액수익적": 0,
            "품의금액자본적": 0, "품의금액수익적": 70,
        }
        row.update(overrides)
        return row

    def normalize(self, rows):
        mapped = self.handler._map_columns(pd.DataFrame(rows))
        return self.handler._normalize_actual_data(mapped)

    def test_amounts_and_type_for_mixed_amounts_apply_to_all_codes(self):
        cases = [
            (0, 70, "955701", 100, 0, "524403"),
            (70, 0, "524403", 0, 100, "955701"),
            (70, 30, "524403", 0, 100, "524403"),
            (70, 30, "955701", 0, 100, "955701"),
            (70, 30, "", 100, 0, ""),
            (70, 30, "999999", 100, 0, ""),
            (0, 0, "955701", 100, 0, ""),
            (None, None, "524403", 0, 100, ""),
        ]
        for code in ["AS093", "AS150", "AS151", "AS999"]:
            for capex, opex, original, plan_capex, plan_opex, expected in cases:
                with self.subTest(code=code, capex=capex, opex=opex):
                    result = self.normalize([self.row(**{
                        "투자코드코드": code, "투자코드유형": original,
                        "계획금액자본적": plan_capex, "계획금액수익적": plan_opex,
                        "품의금액자본적": capex, "품의금액수익적": opex,
                    })])
                    self.assertEqual(result.iloc[0]["계정코드_산출"], expected)
                    self.assertEqual(result.iloc[0]["품의금액합"], (capex or 0) + (opex or 0))

    def test_details_share_approval_classification_without_splitting_by_type(self):
        rows = [
            self.row(**{"품의금액수익적": 0}),
            self.row(**{
                "투자명": "└ 세부 투자", "투자코드코드": "", "투자코드부서": "",
                "투자코드유형": "524403", "계획금액수익적": 0,
                "품의금액자본적": 0, "품의금액수익적": 30,
            }),
            self.row(**{
                "투자명": "└ 세부 투자 2", "투자코드코드": "", "투자코드부서": "",
                "투자코드유형": "", "계획금액수익적": 0,
                "품의금액자본적": 0, "품의금액수익적": 40,
            }),
        ]
        result = self.normalize(rows)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["계정코드_산출"], "524403")
        self.assertEqual(result.iloc[0]["품의금액합"], 70)

    def test_validator_compares_mis_with_approval_based_code(self):
        self.check_validator(self.row())

    def test_validator_uses_type_when_both_amounts_are_positive(self):
        self.check_validator(self.row(**{
            "투자코드유형": "524403", "품의금액자본적": 30, "품의금액수익적": 40,
        }))

    def test_combined_detail_amounts_use_parent_type(self):
        for type_code in ["955701", "524403"]:
            with self.subTest(type_code=type_code):
                result = self.normalize([
                    self.row(**{"투자코드유형": type_code, "품의금액수익적": 0}),
                    self.row(**{
                        "투자명": "└ 자본적 세부 투자", "투자코드코드": "", "투자코드부서": "",
                        "투자코드유형": "", "품의금액자본적": 30, "품의금액수익적": 0,
                    }),
                    self.row(**{
                        "투자명": "└ 수익적 세부 투자", "투자코드코드": "", "투자코드부서": "",
                        "투자코드유형": "", "품의금액자본적": 0, "품의금액수익적": 40,
                    }),
                ])
                self.assertEqual(len(result), 1)
                self.assertEqual(result.iloc[0]["계정코드_산출"], type_code)
                self.assertEqual(result.iloc[0]["품의금액합"], 70)

    def check_validator(self, actual_row):
        targets = self.handler._filter_targets(self.normalize([actual_row]))
        validator = InvestmentValidator(Config())
        for mis_code, expected_error in [("524403", False), ("955701", True)]:
            with self.subTest(mis_code=mis_code):
                mis = pd.DataFrame([{
                    "자코드": "AS093", "공장": "남양주공장", "MIS행수": 1,
                    "계정코드입력여부": True, "계정코드값": mis_code,
                    "투자계획금액": 100000, "품의승인금액": 70000,
                }])
                with (
                    patch.object(validator.mis_handler, "pick_latest_file", return_value=Path("test.xlsx")),
                    patch.object(validator.mis_handler, "load_file", return_value=pd.DataFrame()),
                    patch.object(validator.mis_handler, "aggregate_by_key", return_value=mis),
                    patch.object(validator.actual_handler, "load_file", return_value=(targets, targets)),
                    patch.object(validator, "_detect_missing_parent_code", return_value=pd.DataFrame()),
                    patch.object(validator, "_detect_missing_name_column", return_value=pd.DataFrame()),
                ):
                    result = validator.validate(Path("test-actual.xlsx"))
                self.assertEqual(result["merged"].iloc[0]["기대계정코드"], "524403")
                self.assertEqual(bool(result["merged"].iloc[0]["계정코드오기입"]), expected_error)
                self.assertEqual(len(result["account_mismatch"]), int(expected_error))

    def test_plan_columns_are_optional_and_ignored(self):
        row = self.row()
        del row["계획금액자본적"]
        del row["계획금액수익적"]
        result = self.normalize([row])
        self.assertEqual(result.iloc[0]["계정코드_산출"], "524403")

    def test_missing_approval_columns_do_not_fall_back_to_plan(self):
        row = self.row()
        del row["품의금액자본적"]
        del row["품의금액수익적"]
        with self.assertRaisesRegex(ValueError, "품의금액"):
            self.handler._map_columns(pd.DataFrame([row]))


if __name__ == "__main__":
    unittest.main()
