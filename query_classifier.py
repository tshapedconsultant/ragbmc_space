"""
Clasificador de intención de queries — determina el tipo de prompt a usar.

Tipos de query (QueryType enum):
    INFORMATION — "What is X's business model?", "Tell me about..."
    ADVISORY    — "How can I monetize...", "Should I use subscription..."
    GENERATION  — "Create a BMC for...", "Business model for..."

Algoritmo:
    1. _match_patterns() — scoring por keywords + regex por tipo
    2. Heurísticas adicionales (prefijos, longitud, palabras clave)
    3. Gana el tipo con mayor score; default generation si confianza < 20%

Integración:
    prompt_config.get_prompt_config() llama get_query_type() para seleccionar template.

Tests:
    tests/test_classification.py — 14 casos parametrizados con pytest
"""

import re
from typing import Dict, List, Tuple, Optional
from enum import Enum
from dataclasses import dataclass


class QueryType(Enum):
    """Query intent types."""
    INFORMATION = "information"
    ADVISORY = "advisory"
    GENERATION = "generation"


@dataclass
class ClassificationResult:
    """Result of query classification with confidence score."""
    query_type: QueryType
    confidence: float  # 0.0 to 1.0
    matched_patterns: List[str]
    reasoning: str


# ============================
# COMPREHENSIVE KEYWORD PATTERNS
# ============================

# Information query patterns - seeking factual answers
INFORMATION_PATTERNS = {
    # Direct question patterns
    "keywords": [
        "what is", "what are", "what does", "what do", "what was",
        "tell me about", "tell me", "describe", "explain", "define",
        "show me", "show", "give me", "give",
        "who is", "who are", "when is", "when does",
        "where is", "where does", "which", "list",
    ],
    # Question words that indicate information seeking
    "question_words": [
        "what", "who", "when", "where", "which",
    ],
    # Patterns that indicate factual queries
    "factual_indicators": [
        "business model", "revenue model", "how does", "how do",
        "make money", "revenue streams", "key resources",
        "customer segments", "value propositions", "partnerships",
        "cost structure", "key activities", "channels",
    ],
    # Regex patterns for more flexible matching
    "regex_patterns": [
        r"what (is|are|was|were) .+ (business model|revenue|model|approach)",
        r"(tell me|describe|explain) .+ (business model|model|approach)",
        r"how does .+ (work|operate|function|make money|generate revenue)",
    ],
}

# Advisory query patterns - seeking recommendations or guidance
ADVISORY_PATTERNS = {
    "keywords": [
        "how to", "how can", "how should", "how do i", "how can i",
        "should i", "should we", "can i", "can we", "could i", "could we",
        "would you recommend", "do you recommend", "recommend",
        "advice", "advise", "suggest", "suggestion", "guidance",
        "help me", "help", "need help", "i need", "looking for",
        "what should", "what would", "what do you think",
        "which is better", "which should", "best way", "best practice",
        "strategy", "strategic", "approach", "options",
        "monetize", "monetization", "pricing", "partnership",
        "revenue", "profit", "success", "improve", "optimize",
    ],
    "question_words": [
        "how", "should", "can", "could", "would",
    ],
    "recommendation_indicators": [
        "best", "better", "recommend", "suggest", "advice",
        "strategy", "approach", "should", "way to",
        "monetize", "optimize", "improve", "help",
    ],
    "regex_patterns": [
        r"how (to|can|should|do) .+",
        r"(should|can|could|would) .+",
        r"(recommend|suggest|advise) .+",
        r"what (should|would|is the best) .+",
        r"(best|better) (way|approach|strategy|practice) .+",
        r"help (me|with|to) .+",
        r"i need (help|advice|guidance|suggestions) .+",
        r"looking for (advice|recommendations|suggestions)",
    ],
}

# Generation query patterns - creating new business models
GENERATION_PATTERNS = {
    "keywords": [
        "create", "generate", "make", "build", "design", "develop",
        "for", "business model", "bmc", "canvas",
        "startup", "company", "business", "app", "platform", "service",
        "idea", "concept", "project", "venture",
    ],
    "action_words": [
        "create", "generate", "make", "build", "design", "develop",
        "plan", "outline", "draft", "propose",
    ],
    "creation_indicators": [
        "for a", "for an", "for my", "for our",
        "new business", "new startup", "new app", "new platform",
        "business model for", "bmc for", "canvas for",
    ],
    "regex_patterns": [
        r"(create|generate|make|build|design) .+ (business model|bmc|canvas|for)",
        r"business model (for|of|to) .+",
        r"bmc (for|of|to) .+",
        r"canvas (for|of|to) .+",
        r"(idea|concept|startup|app|platform) .+ (business model|model)",
    ],
}


# ============================
# CLASSIFICATION LOGIC
# ============================

def _match_patterns(query_lower: str, patterns: Dict) -> Tuple[List[str], float]:
    """
    Match query against a pattern dictionary.
    
    Returns:
        Tuple of (matched_patterns_list, confidence_score)
    """
    matches = []
    score = 0.0
    
    # Check keywords (exact matches - higher weight)
    for keyword in patterns.get("keywords", []):
        if keyword in query_lower:
            matches.append(f"keyword: {keyword}")
            score += 0.15  # Each keyword match adds to score
    
    # Check regex patterns (more flexible - higher weight)
    for pattern_str in patterns.get("regex_patterns", []):
        if re.search(pattern_str, query_lower, re.IGNORECASE):
            matches.append(f"regex: {pattern_str}")
            score += 0.25  # Regex matches are more specific
    
    # Check specific indicator patterns (medium weight)
    for indicator in patterns.get("question_words", []) + patterns.get("recommendation_indicators", []) + patterns.get("factual_indicators", []) + patterns.get("action_words", []) + patterns.get("creation_indicators", []):
        if indicator in query_lower:
            matches.append(f"indicator: {indicator}")
            score += 0.1
    
    # Cap confidence at 1.0
    score = min(score, 1.0)
    
    return matches, score


def classify_query(query: str, use_llm_fallback: bool = False, llm=None) -> ClassificationResult:
    """
    Classify query intent with robust pattern matching and optional LLM fallback.
    
    Args:
        query: User's query string
        use_llm_fallback: If True and confidence is low, use LLM for classification
        llm: Optional LLM instance for fallback classification
        
    Returns:
        ClassificationResult with query type, confidence, and reasoning
    """
    if not query or not isinstance(query, str) or not query.strip():
        # Default to generation for empty queries
        return ClassificationResult(
            query_type=QueryType.GENERATION,
            confidence=0.0,
            matched_patterns=[],
            reasoning="Empty or invalid query - defaulting to generation"
        )
    
    query_lower = query.lower().strip()
    
    # Score each query type
    info_matches, info_score = _match_patterns(query_lower, INFORMATION_PATTERNS)
    advisory_matches, advisory_score = _match_patterns(query_lower, ADVISORY_PATTERNS)
    gen_matches, gen_score = _match_patterns(query_lower, GENERATION_PATTERNS)
    
    # Additional heuristics for better classification
    
    # If query starts with information-seeking words, boost info score
    if query_lower.startswith(("what ", "who ", "when ", "where ", "which ", "tell me", "describe", "explain")):
        info_score += 0.2
    
    # If query contains "help", "need", "looking for", boost advisory score
    if any(word in query_lower for word in ["help", "need", "looking for", "i want", "i'm looking"]):
        advisory_score += 0.2
    
    # If query contains creation verbs at the start, boost generation score
    if query_lower.startswith(("create", "generate", "make", "build", "design")):
        gen_score += 0.2
    
    # If query is very short (likely a business idea), boost generation
    words = query_lower.split()
    if len(words) <= 5 and any(word in query_lower for word in ["app", "platform", "service", "startup", "business"]):
        gen_score += 0.15
    
    # Cap all scores
    info_score = min(info_score, 1.0)
    advisory_score = min(advisory_score, 1.0)
    gen_score = min(gen_score, 1.0)
    
    # Determine winning type
    scores = {
        QueryType.INFORMATION: (info_score, info_matches),
        QueryType.ADVISORY: (advisory_score, advisory_matches),
        QueryType.GENERATION: (gen_score, gen_matches),
    }
    
    # Sort by score
    sorted_types = sorted(scores.items(), key=lambda x: x[1][0], reverse=True)
    winning_type, (winning_score, winning_matches) = sorted_types[0]
    
    # Calculate confidence (normalize between types)
    total_score = info_score + advisory_score + gen_score
    if total_score > 0:
        confidence = winning_score / max(total_score, 1.0)  # Normalize
    else:
        confidence = 0.0
    
    # Generate reasoning
    if winning_score > 0.5:
        reasoning = f"Strong match for {winning_type.value} query ({winning_score:.2f} score)"
    elif winning_score > 0.2:
        reasoning = f"Moderate match for {winning_type.value} query ({winning_score:.2f} score)"
    else:
        reasoning = f"Weak match, defaulting to {winning_type.value} ({winning_score:.2f} score)"
    
    # LLM fallback for low confidence queries (future enhancement)
    if use_llm_fallback and confidence < 0.4 and llm is not None:
        try:
            llm_prompt = f"""Classify this query into one of three types:
1. INFORMATION - asking about existing business models or facts
2. ADVISORY - seeking recommendations or guidance
3. GENERATION - requesting creation of a new business model

Query: "{query}"

Respond with only: INFORMATION, ADVISORY, or GENERATION"""
            
            # This would require async LLM call - placeholder for future
            # For now, return the pattern-based result
            reasoning += " (LLM fallback available but not implemented)"
        except Exception:
            pass
    
    # If confidence is very low, default to generation (most common use case)
    if confidence < 0.2:
        winning_type = QueryType.GENERATION
        winning_matches = gen_matches if gen_score > 0 else []
        confidence = 0.3  # Give it some default confidence
        reasoning = "Low confidence - defaulting to generation query (most common use case)"
    
    return ClassificationResult(
        query_type=winning_type,
        confidence=confidence,
        matched_patterns=winning_matches,
        reasoning=reasoning
    )


def get_query_type(query: str) -> QueryType:
    """
    Simple wrapper that returns just the query type.
    For backward compatibility with existing code.
    
    Args:
        query: User's query string
        
    Returns:
        QueryType enum value
    """
    result = classify_query(query)
    return result.query_type



