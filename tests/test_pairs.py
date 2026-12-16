"""Shared paraphrase (must-hit) and near-miss (must-miss) query pairs."""

# Each tuple is (cached_prompt, new_query) that share identical intent.
PARAPHRASE_PAIRS: list[tuple[str, str]] = [
    (
        "How do I reset my password?",
        "I forgot my password, how do I reset it?",
    ),
    (
        "What are your customer support hours?",
        "What hours is customer support open?",
    ),
    (
        "How do I request a refund?",
        "How can I get a refund?",
    ),
    (
        "Do you offer a student discount?",
        "Is there a student discount available?",
    ),
    (
        "Where can I download my invoice?",
        "How do I download my invoice?",
    ),
    (
        "How do I change my email address?",
        "Where can I update my email?",
    ),
    (
        "Do you ship internationally?",
        "Can I order from outside India?",
    ),
    (
        "How long does delivery take?",
        "When will my order arrive?",
    ),
    (
        "How do I contact support?",
        "What is the way to reach your support team?",
    ),
    (
        "How do I delete my account?",
        "I want to close my account, what should I do?",
    ),
    (
        "What payment methods do you accept?",
        "Which ways can I pay?",
    ),
    (
        "How do I track my order?",
        "Where can I see my order status?",
    ),
    (
        "Can I change my username?",
        "Is it possible to edit my username?",
    ),
    (
        "How do I update my billing address?",
        "Where do I change my billing address?",
    ),
    (
        "Is there a free trial?",
        "Can I try the product for free first?",
    ),
]

# Each tuple is (cached_prompt, new_query) that look similar but differ in meaning.
NEAR_MISS_PAIRS: list[tuple[str, str]] = [
    (
        "cancel my order",
        "don't cancel my order",
    ),
    (
        "upgrade my subscription plan",
        "downgrade my subscription plan",
    ),
    (
        "enable two-factor authentication",
        "disable two-factor authentication",
    ),
    (
        "what is the refund policy for annual plans?",
        "what is the cancellation fee for monthly plans?",
    ),
    (
        "how do I export my data as CSV?",
        "how do I delete all my data permanently?",
    ),
    (
        "How do I add a new user?",
        "How do I remove a user?",
    ),
    (
        "turn on notifications",
        "turn off notifications",
    ),
    (
        "How do I pay online?",
        "How do I pay by cash?",
    ),
    (
        "show my last order",
        "show my first order",
    ),
    (
        "how do I lock my account?",
        "how do I unlock my account?",
    ),
    (
        "how do I subscribe to the newsletter?",
        "how do I unsubscribe from the newsletter?",
    ),
    (
        "how do I change my password?",
        "how do I change my email address?",
    ),
    (
        "what is the price of the basic plan?",
        "what is the price of the premium plan?",
    ),
    (
        "how do I enable dark mode?",
        "how do I disable dark mode?",
    ),
    (
        "can I get a refund within 7 days?",
        "can I get a refund after 30 days?",
    ),
]
