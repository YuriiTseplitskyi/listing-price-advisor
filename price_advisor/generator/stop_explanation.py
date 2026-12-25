"""The refusal text in Ukrainian, built from the rules that failed."""

from __future__ import annotations

from price_advisor.confidence import (
    ModelConfidenceResult,
    RetrievalConfidenceResult,
    RuleCheckResult,
)

from .contracts import DecisionExplanation

STOP_SUMMARY_UK = "Неможливо передбачити ціну на цей товар."
ADD_DETAILS_UK = "Додайте більше інформації про товар."
TRY_LATER_UK = "Спробуйте повторити оцінку пізніше або уточніть характеристики й стан товару."


def _rule_summary_uk(rule: RuleCheckResult) -> str:
    actual, threshold = rule.actual_value, rule.threshold_value
    if rule.rule_key == "retrieval.enough_similar_products":
        return (
            f"У релевантному часовому вікні знайдено лише {int(actual)} схожих оголошень, "
            f"а потрібно щонайменше {int(threshold)}."
        )
    if rule.rule_key == "retrieval.price_range_not_too_wide":
        return (
            "Розкид цін серед схожих товарів занадто великий: "
            f"фактичне співвідношення {actual:.2f}, допустиме {threshold:.2f}."
        )
    if rule.rule_key == "model.confidence_threshold":
        return (
            f"Впевненість моделі занадто низька: {actual:.2f} "
            f"при мінімально потрібних {threshold:.2f}."
        )
    if rule.rule_key == "model.prediction_not_too_far_from_similar_median":
        return (
            "Прогноз моделі занадто далеко від медіани схожих оголошень: "
            f"відхилення {actual:.2f}, допустиме {threshold:.2f}."
        )
    return rule.explanation


def _explanation(rules: list[RuleCheckResult], next_steps: list[str]) -> DecisionExplanation:
    failed = [rule for rule in rules if not rule.passed]
    return DecisionExplanation(
        summary_uk=STOP_SUMMARY_UK,
        detailed_explanation_uk=" ".join(_rule_summary_uk(rule) for rule in failed),
        next_steps_uk=next_steps,
        failed_rules=[
            {
                "rule_key": rule.rule_key,
                "actual_value": rule.actual_value,
                "threshold_value": rule.threshold_value,
            }
            for rule in failed
        ],
    )


def build_retrieval_stop_explanation(result: RetrievalConfidenceResult) -> DecisionExplanation:
    return _explanation(
        [result.enough_similar_products_rule, result.price_range_rule], [ADD_DETAILS_UK]
    )


def build_model_stop_explanation(result: ModelConfidenceResult) -> DecisionExplanation:
    return _explanation(
        [result.model_confidence_rule, result.prediction_vs_median_rule],
        [ADD_DETAILS_UK, TRY_LATER_UK],
    )
