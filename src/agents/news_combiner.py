def combine_news(query: str, summary: str, insights: str, trends: str, contrarian: str) -> str:
    divider = "─" * 50

    return f"""
╔══════════════════════════════════════════════════╗
  NEWS ANALYSIS  |  {query[:44]}
╚══════════════════════════════════════════════════╝

📰  SUMMARY
{divider}
{summary}

💡  KEY INSIGHTS
{divider}
{insights}

📈  FUTURE TRENDS
{divider}
{trends}

⚠️  WHAT COULD GO WRONG
{divider}
{contrarian}

{divider}
"""
