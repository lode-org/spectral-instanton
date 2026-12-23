`GoldenRefusal` is `#[non_exhaustive]`: a `match` on it in another crate needs a wildcard arm, and later versions can refuse more cases without breaking one.
