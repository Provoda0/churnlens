"""Retention playbook: turn risk drivers into concrete, prioritized actions."""

from __future__ import annotations

from .schemas import Action, CustomerFeatures, Driver


def _contract_action(driver: Driver, customer: CustomerFeatures) -> Action | None:
    if customer.contract != "Month-to-month":
        return None
    return Action(
        title="Offer a term-plan incentive",
        detail=(
            f"A month-to-month contract adds {driver.impact_pp:.1f} pp of risk versus the "
            "reference profile. Test a discounted 12-month plan or a loyalty rate before "
            "the next renewal window."
        ),
        based_on="contract",
    )


def _tenure_action(driver: Driver, customer: CustomerFeatures) -> Action | None:
    if customer.tenure > 12:
        return None
    return Action(
        title="Strengthen early onboarding",
        detail=(
            f"With {customer.tenure} month{'s' if customer.tenure != 1 else ''} of tenure, "
            "habits are still forming. Schedule a 30-day setup review and confirm the "
            "customer is already getting value from the service."
        ),
        based_on="tenure",
    )


def _internet_action(driver: Driver, customer: CustomerFeatures) -> Action | None:
    if customer.internet_service != "Fiber optic":
        return None
    return Action(
        title="Run a proactive service review",
        detail=(
            f"Fiber optic is contributing {driver.impact_pp:.1f} pp of risk. Check speed, "
            "reliability and bill clarity before the customer starts comparing providers."
        ),
        based_on="internet_service",
    )


def _monthly_charge_action(driver: Driver, customer: CustomerFeatures) -> Action | None:
    if customer.monthly_charges < 65:
        return None
    return Action(
        title="Revisit price-to-value",
        detail=(
            f"The current bill is pushing risk up by {driver.impact_pp:.1f} pp. Review the "
            "plan and right-size the bundle instead of waiting for a cancellation call."
        ),
        based_on="monthly_charges",
    )


def _payment_action(driver: Driver, customer: CustomerFeatures) -> Action | None:
    if customer.payment_method != "Electronic check":
        return None
    return Action(
        title="Make autopay the easy choice",
        detail=(
            f"Electronic check adds {driver.impact_pp:.1f} pp of risk. Offer a one-step "
            "switch to automatic payments, with a small incentive if needed."
        ),
        based_on="payment_method",
    )


def _tech_support_action(driver: Driver, customer: CustomerFeatures) -> Action | None:
    if customer.tech_support or customer.internet_service == "No":
        return None
    return Action(
        title="Bundle proactive support",
        detail=(
            f"Missing tech support is adding {driver.impact_pp:.1f} pp of risk. Offer a "
            "free support trial and close any open service issues during the same call."
        ),
        based_on="tech_support",
    )


def _security_action(driver: Driver, customer: CustomerFeatures) -> Action | None:
    if customer.online_security or customer.internet_service == "No":
        return None
    return Action(
        title="Add a security bundle",
        detail=(
            f"Online security is absent and adds {driver.impact_pp:.1f} pp of risk. Bundle "
            "security with the current plan so the customer sees more value per dollar."
        ),
        based_on="online_security",
    )


def _backup_action(driver: Driver, customer: CustomerFeatures) -> Action | None:
    if customer.online_backup or customer.internet_service == "No":
        return None
    return Action(
        title="Offer backup coverage",
        detail=(
            f"Missing online backup adds {driver.impact_pp:.1f} pp of risk. A low-cost "
            "backup add-on can increase stickiness and protect the customer's data."
        ),
        based_on="online_backup",
    )


def _device_action(driver: Driver, customer: CustomerFeatures) -> Action | None:
    if customer.device_protection or customer.internet_service == "No":
        return None
    return Action(
        title="Bundle device protection",
        detail=(
            f"Device protection is missing and adds {driver.impact_pp:.1f} pp of risk. "
            "Offer a trial bundle that covers the devices already connected to the plan."
        ),
        based_on="device_protection",
    )


def _paperless_action(driver: Driver, customer: CustomerFeatures) -> Action | None:
    if not customer.paperless_billing:
        return None
    return Action(
        title="Audit the digital billing experience",
        detail=(
            f"Paperless billing adds {driver.impact_pp:.1f} pp of risk. Paperless customers "
            "see every charge, so make the next bill easy to understand or offer a "
            "paper-statement option."
        ),
        based_on="paperless_billing",
    )


_RULES = {
    "contract": _contract_action,
    "tenure": _tenure_action,
    "internet_service": _internet_action,
    "monthly_charges": _monthly_charge_action,
    "payment_method": _payment_action,
    "tech_support": _tech_support_action,
    "online_security": _security_action,
    "online_backup": _backup_action,
    "device_protection": _device_action,
    "paperless_billing": _paperless_action,
}


def build_actions(
    customer: CustomerFeatures,
    tier: str,
    drivers: list[Driver],
) -> list[Action]:
    """Return up to three tailored next steps, highest-impact driver first."""

    if tier == "low":
        actions: list[Action] = []
        protective = [driver for driver in drivers if driver.impact_pp <= -0.5]
        if protective:
            driver = protective[0]  # drivers are sorted by absolute impact
            actions.append(
                Action(
                    title="Reinforce what is working",
                    detail=(
                        f"{driver.label} is currently a protective factor, sitting "
                        f"{abs(driver.impact_pp):.1f} pp below the reference profile. Keep "
                        "the experience consistent and acknowledge the customer's loyalty."
                    ),
                    based_on=driver.feature,
                )
            )
        actions.append(
            Action(
                title="Check in before renewal",
                detail=(
                    "Low risk does not mean no risk. Hold a short value review at least "
                    "30 days before the contract ends to protect the renewal."
                ),
                based_on=None,
            )
        )
        actions.append(
            Action(
                title="Watch for bill shocks",
                detail=(
                    "Re-run the score after a price change, plan downgrade or service "
                    "issue. Those shifts can move a low-risk account quickly."
                ),
                based_on=None,
            )
        )
        return actions[:3]

    actions = []
    used: set[str] = set()
    positive_drivers = sorted(
        (driver for driver in drivers if driver.impact_pp > 0.2),
        key=lambda driver: driver.impact_pp,
        reverse=True,
    )
    for driver in positive_drivers:
        rule = _RULES.get(driver.feature)
        if rule is None or driver.feature in used:
            continue
        action = rule(driver, customer)
        if action is not None:
            actions.append(action)
            used.add(driver.feature)
        if len(actions) == 3:
            return actions

    fallbacks = [
        Action(
            title="Reach out before the renewal window",
            detail=(
                "Open a conversation before the next billing or contract decision. Ask "
                "what would make the service a clear keep, then route the answer to "
                "retention."
            ),
            based_on=None,
        ),
        Action(
            title="Assign a retention owner",
            detail=(
                "Give the account a single owner for the next 30 days and re-score after "
                "the first follow-up so the intervention can be measured."
            ),
            based_on=None,
        ),
        Action(
            title="Lead with value, not discount",
            detail=(
                "Summarize the features the customer actually uses and pair any offer "
                "with a clear reason to stay."
            ),
            based_on=None,
        ),
    ]
    for fallback in fallbacks:
        if len(actions) == 3:
            break
        actions.append(fallback)
    return actions[:3]
