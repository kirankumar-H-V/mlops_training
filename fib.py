def fibonacci_generator(n):
    """Generate the first n Fibonacci numbers"""
    a, b = 0, 1
    for _ in range(n):
        yield a
        a, b = b, a + b


def fibonacci_memo(n, memo=None):
    """Return the nth Fibonacci number using memoization (0-indexed)."""
    if memo is None:
        memo = {0: 0, 1: 1}
    if n in memo:
        return memo[n]
    memo[n] = fibonacci_memo(n - 1, memo) + fibonacci_memo(n - 2, memo)
    return memo[n]

n = int(input("Enter the number of Fibonacci numbers to generate: "))
print(list(fibonacci_generator(n)))
if n > 0:
    print(f"{n - 1}th Fibonacci number (memoization): {fibonacci_memo(n - 1)}")
