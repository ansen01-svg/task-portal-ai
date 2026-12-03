from decimal import Decimal

# USD per 1M tokens: (input, output). Update when prices change.
PRICES: dict[str, tuple[Decimal, Decimal]] = {
    "claude-opus-5-5": (Decimal(4), Decimal(20)),
    "claude-sonnet-5-5": (Decimal(2), Decimal(10)),
    "claude-haiku-5-5": (Decimal("0.10"), Decimal("0.50")),
}

# Prompt caching, as multiples of the input price: writing to the cache costs more than a
# normal input token, reading from it costs a tenth. Check the pricing page when updating.
CACHE_WRITE_MULTIPLIER = Decimal("1.25")
CACHE_READ_MULTIPLIER = Decimal("0.1")


def calculate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_write_tokens: int = 0,
    cache_read_tokens: int = 0,
) -> Decimal | None:
    """input_tokens are the uncached ones, as the API reports them."""
    prices = PRICES.get(model)
    if prices is None:
        return None  # unknown or local model
    input_price, output_price = prices
    return (
        input_tokens * input_price
        + cache_write_tokens * input_price * CACHE_WRITE_MULTIPLIER
        + cache_read_tokens * input_price * CACHE_READ_MULTIPLIER
        + output_tokens * output_price
    ) / 1_000_000
