"""
Servicio de búsqueda web — verificación factual, no generación primaria.

Rol en la arquitectura DB-first (rag_service.search_and_answer):
    - extract_company_name()  → detecta empresa en la query
    - verify_company()        → DuckDuckGo: existe y nombre bien escrito (PRE-RAG)
    - verify_claim()          → red de seguridad en bmc_validator para items [NO SOURCE]

    La generación del BMC NO pasa por retrieve_business_model(). Ese pipeline
    (search → LLM → estructurar BMC) queda disponible para usos auxiliares
    o scripts, pero el flujo principal usa solo modelos de business-models-json.txt.

Funciones principales:
    verify_company(name)          → CompanyVerificationResult (pre-check antes del RAG)
    verify_claim(claim, company)  → (is_verified, score 0.0–1.0) vía DuckDuckGo
    extract_company_name(query)   → nombre de empresa o None
    retrieve_business_model()     → pipeline legacy (web → BMC estructurado)

Normalización de bloques (_limit_and_score_blocks):
    - Trunca/prioriza a BMC_MAX_ITEMS (5) items por bloque
    - position_factor normalizado por len(items), no por constante 3

Dependencias:
    duckduckgo-search (DDGS)
    langchain-openai (ChatOpenAI — solo en retrieve_business_model)
    bmc_parser (parse_bmc_output, normalize_block_items, BMC_MAX_ITEMS)
"""

import re
import logging
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import List, Dict, Optional, Tuple
from urllib.parse import urlparse
from duckduckgo_search import DDGS
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

from bmc_parser import parse_bmc_output, BMC_MAX_ITEMS, BMC_MIN_ITEMS, normalize_block_items

logger = logging.getLogger(__name__)

# Confianza mínima para aceptar que la empresa existe en web
COMPANY_VERIFY_MIN_SCORE = 0.45

_COMPANY_STOP_WORDS = frozenset({
    "the", "and", "for", "inc", "ltd", "llc", "corp", "corporation",
    "company", "group", "holding", "international", "global",
})

_INDUSTRY_HINT_KEYWORDS = (
    "ride-hailing", "ride hailing", "mobility", "movilidad", "vtc", "transporte",
    "food delivery", "grocery delivery", "delivery platform", "taxi", "taxi app",
    "drivers", "couriers", "marketplace", "sharing economy",
    "subscription", "streaming", "e-commerce", "ecommerce", "fintech",
    "social network", "professional network", "ghost kitchen", "fast food",
    "cloud computing", "saas", "advertising", "recruitment",
)

_TITLE_TRAIL_STOP = frozenset({
    "wikipedia", "linkedin", "facebook", "twitter", "youtube", "instagram",
    "crunchbase", "glassdoor", "indeed", "reddit", "news", "home", "login",
    "careers", "jobs", "about", "official site", "official website",
})


@dataclass
class CompanyVerificationResult:
    """Resultado de verificar existencia y ortografía de una empresa vía web."""

    input_name: str
    verified_name: str
    exists: bool
    confidence: float
    suggestions: List[str] = field(default_factory=list)
    source_hint: str = ""
    industry_hints: str = ""
    inconclusive: bool = False

    @property
    def was_renamed(self) -> bool:
        return self.verified_name.strip().lower() != self.input_name.strip().lower()


class WebSearchService:
    """Service for searching and extracting business model information from the web."""
    
    def __init__(self, llm: Optional[ChatOpenAI] = None):
        """
        Initialize web search service.
        
        Args:
            llm: Optional LLM instance for extracting structured business model data
        """
        self.llm = llm
        self.ddgs = DDGS()
    
    def search_business_model(self, company_name: str, max_results: int = 5) -> List[Dict[str, str]]:
        """
        Search for business model information about a company.
        
        Args:
            company_name: Name of the company to search for
            max_results: Maximum number of search results to return
            
        Returns:
            List of search results with title, snippet, and URL
        """
        try:
            query = f"{company_name} business model canvas revenue streams value proposition"
            results = list(self.ddgs.text(query, max_results=max_results))
            
            logger.info(f"🔍 Found {len(results)} search results for '{company_name}'")
            return results
        except Exception as e:
            logger.error(f"Error searching for '{company_name}': {e}")
            return []
    
    def verify_claim(self, claim: str, company_name: str) -> Tuple[bool, float]:
        """
        Verify a specific claim about a company using web search.
        
        Args:
            claim: The claim to verify (e.g., "Shopify charges transaction fees")
            company_name: Name of the company
            
        Returns:
            Tuple of (is_verified, reliability_score) where reliability_score is 0.0-1.0
        """
        try:
            # Skip verification for placeholder items
            if not claim or claim.lower() in ['not available', 'no data', 'n/a', 'none']:
                return False, 0.0
            
            # Extract key terms from claim (remove common words)
            claim_words = [w for w in claim.lower().split() if w not in ['the', 'a', 'an', 'and', 'or', 'of', 'in', 'on', 'at', 'to', 'for']]
            if len(claim_words) < 2:
                return False, 0.0
            
            # Search for the specific claim with better query
            key_terms = ' '.join(claim_words[:4])  # Use up to 4 key terms
            query = f"{company_name} {key_terms}"
            results = list(self.ddgs.text(query, max_results=5))
            
            if not results:
                return False, 0.0
            
            # Check if claim appears in search results with better matching
            claim_lower = claim.lower()
            matches = 0
            total_score = 0.0
            
            for result in results:
                content = f"{result.get('title', '')} {result.get('body', '')}".lower()
                
                # Exact match gets highest score
                if claim_lower in content:
                    matches += 1
                    total_score += 1.0
                # Partial match with key terms
                elif sum(1 for word in claim_words[:3] if word in content) >= 2:
                    matches += 1
                    total_score += 0.7
                # Single key term match
                elif any(word in content for word in claim_words[:3]):
                    matches += 1
                    total_score += 0.4
            
            # Calculate reliability score (average of match scores)
            if matches > 0:
                reliability = min(total_score / len(results), 1.0)
            else:
                reliability = 0.0
            
            return matches > 0, reliability
            
        except Exception as e:
            logger.warning(f"Error verifying claim '{claim}': {e}")
            return False, 0.0
    
    def extract_company_name(self, query: str) -> Optional[str]:
        """
        Extract company name from a query using simple heuristics.
        
        Args:
            query: User query string
            
        Returns:
            Extracted company name or None if not found
        """
        # Allow dotted domains (taxi.me), hyphens, ampersands. Apostrophe is NOT
        # in the class so the possessive "'s" is consumed by the (?:'s|...) tail
        # instead of being swallowed into the name (avoids "Uber's" / "Netflix's").
        _name = r"[A-Za-z0-9][A-Za-z0-9.\-&]*"
        patterns = [
            rf"(?:what is|tell me about|explain|describe|show me)\s+({_name})(?:'s|\s+business|\s+model|\?|$)",
            rf"({_name})(?:'s|\s+business model|\s+revenue|\s+how does)",
            rf"business model (?:of|for)\s+({_name})(?:\?|$)",
        ]

        for pattern in patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                company = match.group(1).strip()
                # Safety net: strip a trailing possessive or stray punctuation.
                company = re.sub(r"'s$", "", company, flags=re.IGNORECASE).strip(" .,'")
                # Filter out common words that aren't company names
                if company and len(company) > 2 and company.lower() not in ['the', 'a', 'an', 'this', 'that']:
                    return company

        return None

    @staticmethod
    def _search_name_variants(name: str) -> List[str]:
        """DDG often fails on all-lowercase brands (cabify) but works title-cased (Cabify)."""
        stripped = name.strip()
        if not stripped:
            return []
        variants = [stripped]
        if stripped.islower() or stripped.isupper():
            if "." not in stripped and "-" not in stripped:
                variants.append(stripped.title())
        if " " in stripped:
            titled = stripped.title()
            if titled not in variants:
                variants.append(titled)
        return list(dict.fromkeys(variants))

    def _company_search_queries(self, company_name: str) -> List[str]:
        variants = self._search_name_variants(company_name)
        # Proper-case variants first — DDG often ignores all-lowercase brands.
        variants = sorted(variants, key=lambda v: (v == v.lower(), len(v)))

        queries: List[str] = []
        for variant in variants:
            queries.extend([
                variant,
                f"{variant} company",
                f"{variant} VTC movilidad",
                f"{variant} Wikipedia",
            ])
        return list(dict.fromkeys(queries))

    def _fetch_company_search_results(
        self, company_name: str, max_results: int = 8
    ) -> List[Dict[str, str]]:
        """Try several query phrasings / capitalizations until DDG returns hits."""
        merged: List[Dict[str, str]] = []
        seen_hrefs: set[str] = set()

        for query in self._company_search_queries(company_name):
            if len(merged) >= max_results:
                break
            try:
                batch = list(self.ddgs.text(query, max_results=max_results))
            except Exception as exc:
                logger.debug("Company search query failed (%r): %s", query, exc)
                continue
            if not batch:
                time.sleep(0.25)
                continue
            for item in batch:
                href = item.get("href") or item.get("link") or ""
                key = href or (item.get("title", "") + item.get("body", ""))[:200]
                if key in seen_hrefs:
                    continue
                seen_hrefs.add(key)
                merged.append(item)
                if len(merged) >= max_results:
                    break

        return merged

    def verify_company(self, company_name: str) -> CompanyVerificationResult:
        """
        Verifica vía DuckDuckGo que la empresa existe y corrige la ortografía si hace falta.

        Se ejecuta ANTES del RAG cuando la query menciona una empresa concreta.
        Fail-closed: si DuckDuckGo falla o no hay evidencia, no se continúa.
        """
        name = (company_name or "").strip()
        if not name:
            return CompanyVerificationResult("", "", False, 0.0)

        try:
            results = self._fetch_company_search_results(name)

            if not results:
                logger.warning("No web results for company '%s' (inconclusive)", name)
                return CompanyVerificationResult(
                    input_name=name,
                    verified_name=name.title() if name.islower() and name.isalpha() else name,
                    exists=False,
                    confidence=0.0,
                    suggestions=[],
                    inconclusive=True,
                    source_hint="(web check unavailable)",
                )

            name_lower = name.lower()
            tokens = [
                t for t in re.findall(r"[a-zA-Z]{3,}", name_lower)
                if t not in _COMPANY_STOP_WORDS
            ]

            best_score = 0.0
            best_canonical = name
            source_hint = ""
            candidate_names: List[str] = []
            title_hit = False

            for result in results:
                title = result.get("title", "") or ""
                body = result.get("body", "") or ""
                href = result.get("href") or result.get("link") or ""
                title_lower = title.lower()

                score = 0.0
                if name_lower in title_lower:
                    score = 0.95
                    title_hit = True
                elif self._href_confirms_brand(name_lower, href):
                    score = 0.90
                    title_hit = True
                elif tokens and all(t in title_lower for t in tokens if len(t) >= 4):
                    score = 0.85
                    title_hit = True
                elif name_lower in body.lower():
                    score = 0.35

                canonical = self._extract_company_name_from_title(title)
                if canonical:
                    candidate_names.append(canonical)

                if score > best_score:
                    best_score = score
                    best_canonical = canonical or name
                    source_hint = title[:120]

            suggestions = self._unique_suggestions(candidate_names, exclude=name)
            industry_hints = self._extract_industry_hints(results)

            # Aceptar solo con match en título O corrección ortográfica clara
            exists = title_hit and best_score >= COMPANY_VERIFY_MIN_SCORE
            verified_name = name

            if not exists and suggestions and self._names_are_similar(name, suggestions[0]):
                resolved = self._resolve_verified_name(name, suggestions[0], suggestions[0], suggestions)
                if self._names_are_similar(name, resolved):
                    exists = True
                    verified_name = resolved
                    best_score = max(best_score, 0.72)
                    title_hit = True
                    logger.info(
                        "Company name corrected via suggestion: '%s' → '%s'",
                        name,
                        verified_name,
                    )
            elif exists:
                verified_name = self._resolve_verified_name(
                    name, verified_name, best_canonical, suggestions
                )

            if exists and verified_name.lower() == name_lower and name.islower() and name.isalpha():
                verified_name = name.title()

            logger.info(
                "Company verify '%s': exists=%s confidence=%.2f verified='%s' hints='%s'",
                name,
                exists,
                best_score,
                verified_name,
                industry_hints,
            )
            return CompanyVerificationResult(
                input_name=name,
                verified_name=verified_name,
                exists=exists,
                confidence=best_score,
                suggestions=suggestions[:3] if not exists else [],
                source_hint=source_hint,
                industry_hints=industry_hints,
            )

        except Exception as exc:
            logger.warning("Company verification failed for '%s': %s", name, exc)
            return CompanyVerificationResult(
                input_name=name,
                verified_name=name.title() if name.islower() and name.isalpha() else name,
                exists=False,
                confidence=0.0,
                source_hint="(web check unavailable)",
                inconclusive=True,
            )

    @staticmethod
    def _href_confirms_brand(name_lower: str, href: str) -> bool:
        """True when the result URL is the brand's official domain (e.g. lyft.com)."""
        if not href or not name_lower:
            return False
        try:
            host = urlparse(href).netloc.lower().removeprefix("www.")
        except Exception:
            return False
        if not host:
            return False
        if host == name_lower or host.startswith(f"{name_lower}."):
            return True
        domain_label = host.split(".")[0]
        return domain_label == name_lower

    @staticmethod
    def _extract_industry_hints(results: List[Dict[str, str]], max_hints: int = 5) -> str:
        """Keywords from web snippets to enrich FAISS retrieval (e.g. ride-hailing → Uber)."""
        found: List[str] = []
        seen: set[str] = set()
        for result in results[:6]:
            text = f"{result.get('title', '')} {result.get('body', '')}".lower()
            for keyword in _INDUSTRY_HINT_KEYWORDS:
                key = keyword.lower()
                if key in text and key not in seen:
                    seen.add(key)
                    found.append(keyword.replace(" ", "-"))
                    if len(found) >= max_hints:
                        return " ".join(found)
        return " ".join(found)

    @staticmethod
    def _extract_brand_token(input_name: str, phrase: str) -> Optional[str]:
        """Pull the matching brand token from a long marketing title."""
        inp = input_name.strip()
        if not inp or not phrase:
            return None
        inp_lower = inp.lower()
        if inp_lower not in phrase.lower():
            return None
        match = re.search(rf"\b({re.escape(inp)})\b", phrase, re.IGNORECASE)
        if match:
            token = match.group(1)
            return token.title() if inp.islower() else token
        for word in re.findall(r"\b[A-Z][a-zA-Z]+\b", phrase):
            if word.lower() == inp_lower:
                return word
        return inp.title() if inp.isalpha() else inp

    def _resolve_verified_name(
        self,
        input_name: str,
        current: str,
        best_canonical: str,
        suggestions: List[str],
    ) -> str:
        """Prefer short brand names over long SEO page titles."""
        inp = input_name.strip()

        for cand in [best_canonical] + list(suggestions) + [current]:
            if not cand or len(cand.split()) <= 4:
                continue
            brand = self._extract_brand_token(inp, cand)
            if brand:
                return brand

        for cand in [current, best_canonical] + list(suggestions):
            if not cand:
                continue
            if len(cand.split()) <= 4 and self._names_are_similar(inp, cand):
                return cand.strip()

        return inp.title() if inp.islower() and inp.isalpha() else inp

    @staticmethod
    def _extract_company_name_from_title(title: str) -> Optional[str]:
        """Extrae el nombre probable de empresa del título de un resultado web."""
        if not title:
            return None
        for sep in (" | ", " - ", " — ", " – ", ": "):
            if sep in title:
                parts = [p.strip() for p in title.split(sep) if p.strip()]
                if len(parts) >= 2:
                    tail = parts[-1]
                    tail_lower = tail.lower()
                    if tail_lower not in _TITLE_TRAIL_STOP and (
                        len(tail.split()) <= 4
                        and re.match(r"^[A-Za-z0-9]", tail)
                        and not tail.lower().startswith(("http", "www"))
                    ):
                        return tail
                candidate = parts[0].strip()
                if 2 < len(candidate) <= 80:
                    return candidate
        cleaned = title.strip()
        return cleaned if 2 < len(cleaned) <= 80 else None

    @staticmethod
    def _names_are_similar(a: str, b: str) -> bool:
        """True si b parece una corrección ortográfica de a."""
        a_lower, b_lower = a.lower().strip(), b.lower().strip()
        a_words = a_lower.split()
        b_words = b_lower.split()

        # Entrada de una palabra vs título SEO largo: comparar solo tokens, no frase entera
        if len(a_words) == 1 and len(b_words) > 3:
            return any(
                SequenceMatcher(None, a_words[0], w).ratio() >= 0.78
                for w in re.findall(r"[a-zA-Z]{3,}", b_lower)
            )

        if a_lower in b_lower or b_lower in a_lower:
            return True
        if SequenceMatcher(None, a_lower, b_lower).ratio() >= 0.78:
            return True
        ta = {t for t in re.findall(r"[a-zA-Z]{3,}", a_lower) if t not in _COMPANY_STOP_WORDS}
        tb = {t for t in re.findall(r"[a-zA-Z]{3,}", b_lower) if t not in _COMPANY_STOP_WORDS}
        if ta and tb:
            overlap = len(ta & tb) / max(len(ta), len(tb))
            if overlap >= 0.5:
                return True
        return False

    @staticmethod
    def _unique_suggestions(candidates: List[str], exclude: str) -> List[str]:
        seen: set[str] = set()
        out: List[str] = []
        exclude_lower = exclude.lower()
        for c in candidates:
            key = c.strip().lower()
            if not key or key == exclude_lower or key in seen:
                continue
            seen.add(key)
            out.append(c.strip())
        return out

    def extract_business_model_from_search(self, company_name: str, search_results: List[Dict[str, str]], reference_models: Optional[List[Dict]] = None) -> Optional[Dict[str, str]]:
        """
        Extract structured business model information from search results using LLM.
        Uses reference models from the database as structural templates.
        
        Args:
            company_name: Name of the company
            search_results: List of search results from web search
            reference_models: Optional list of similar business models from database to use as templates
            
        Returns:
            Dictionary with business model information in BMC format, or None if extraction fails
        """
        if not self.llm:
            logger.warning("LLM not available for business model extraction")
            return None
        
        if not search_results:
            return None
        
        # Combine search results into context
        web_context = "\n\n".join([
            f"**{i+1}. {result.get('title', 'No title')}**\n"
            f"URL: {result.get('href', 'No URL')}\n"
            f"Content: {result.get('body', 'No content')}\n"
            for i, result in enumerate(search_results[:5])
        ])
        
        # Build reference models context if provided
        reference_context = ""
        if reference_models:
            reference_context = "\n\n**Reference Business Models from Database (Use as Structural Templates):**\n\n"
            for i, model in enumerate(reference_models[:3], 1):  # Use top 3 similar models
                reference_context += f"**Example Model {i}:**\n{model}\n\n"
        
        # Prompt for extracting business model information using database models as templates
        extraction_prompt = f"""You are a business analyst. Extract and structure business model information for {company_name} from the internet search results below.

**Internet Search Results:**
{web_context}
{reference_context}

**Task:**
1. Extract factual information about {company_name} from the internet search results
2. Use the reference business models from the database as STRUCTURAL TEMPLATES to format the information
3. Follow the same structure, format, and level of detail as the reference models
4. Fill in the business model canvas components based on the internet data, structured like the reference models

**Output Format (use semicolons to separate sections, commas to separate items within sections):**

Value Propositions: [2-5 items, extract from internet, format like reference models];
Customer Segments: [2-5 items, extract from internet, format like reference models];
Channels: [2-5 items, extract from internet, format like reference models];
Customer Relationships: [2-5 items, extract from internet, format like reference models];
Revenue Streams: [2-5 items, extract from internet, format like reference models];
Key Resources: [2-5 items, extract from internet, format like reference models];
Key Activities: [2-5 items, extract from internet, format like reference models];
Key Partnerships: [2-5 items, extract from internet, format like reference models];
Cost Structure: [2-5 items, extract from internet, format like reference models];

**CRITICAL REQUIREMENTS:**
- You MUST include ALL 9 mandatory Business Model Canvas blocks listed above
- Each block MUST have between 2 and 5 items — prioritize quality over quantity
- PRIORITIZE information that is clearly stated in the search results
- AVOID speculative or unverifiable claims - if you cannot find clear evidence, use "Not available" instead
- Structure and format it EXACTLY like the reference models from the database
- If information is missing, use "Not available" rather than making up information
- NEVER skip any of the 9 blocks - all must be present in your response
- Match the style, detail level, and format of the reference models

**Verify before responding:** Check that you have included all 9 blocks:
1. Value Propositions ✓
2. Customer Segments ✓
3. Channels ✓
4. Customer Relationships ✓
5. Revenue Streams ✓
6. Key Resources ✓
7. Key Activities ✓
8. Key Partnerships ✓
9. Cost Structure ✓

Business Model Canvas for {company_name}:"""

        try:
            response = self.llm.invoke([HumanMessage(content=extraction_prompt)]).content
            
            # Parse the response into structured format
            bmc_data = self._parse_extracted_bmc(response, company_name)

            # Normaliza cada bloque a 2-5 items (BMC_MAX_ITEMS) y calcula
            # un score de fiabilidad por item vía verify_claim.
            if bmc_data:
                bmc_data = self._limit_and_score_blocks(bmc_data, company_name)
            
            return bmc_data
            
        except Exception as e:
            logger.error(f"Error extracting business model for {company_name}: {e}")
            return None
    
    def _parse_extracted_bmc(self, extracted_text: str, company_name: str) -> Dict[str, str]:
        """
        Parse extracted business model text into structured format.
        
        Args:
            extracted_text: Raw extracted text from LLM
            company_name: Name of the company
            
        Returns:
            Dictionary with instruction and output fields matching database format
        """
        # Clean up the extracted text
        cleaned = extracted_text.strip()
        
        # Remove markdown formatting if present
        cleaned = re.sub(r'\*\*([^*]+)\*\*', r'\1', cleaned)
        cleaned = re.sub(r'#+\s*', '', cleaned)
        
        # Validate and ensure all 9 mandatory blocks are present
        required_blocks = [
            "Value Propositions", "Customer Segments", "Channels",
            "Customer Relationships", "Revenue Streams", "Key Resources",
            "Key Activities", "Key Partnerships", "Cost Structure"
        ]
        
        # Check if all blocks are present
        missing_blocks = []
        for block in required_blocks:
            if block not in cleaned:
                missing_blocks.append(block)
        
        # Add missing blocks with default values
        if missing_blocks:
            logger.warning(f"Missing BMC blocks for {company_name}: {missing_blocks}")
            for block in missing_blocks:
                cleaned += f"; {block}: Not available"
        
        # Ensure it follows the expected format if completely empty
        if not cleaned:
            cleaned = "Value Propositions: Not available; Customer Segments: Not available; Channels: Not available; Customer Relationships: Not available; Revenue Streams: Not available; Key Resources: Not available; Key Activities: Not available; Key Partnerships: Not available; Cost Structure: Not available;"
        
        return {
            "instruction": f"Business Model Canvas of {company_name}",
            "output": cleaned,
            "source": "web_search"
        }
    
    def _limit_and_score_blocks(self, bmc_data: Dict[str, str], company_name: str) -> Dict[str, str]:
        """
        Normaliza cada bloque a BMC_MAX_ITEMS y calcula reliability scores.

        El score por item es base (verify_claim) + dos ajustes pequeños:
            - position_factor: penaliza levemente posiciones bajas para diferenciar
              ítems empatados. Se normaliza por el TAMAÑO REAL de la lista (no por
              una constante 3) para que el factor sea consistente con 2-5 items.
            - length_factor: bonus por items más detallados (cap a 3%).
        """
        blocks = parse_bmc_output(bmc_data.get('output', ''))

        verified_blocks = {}
        reliability_scores = {}

        for block_name, items in blocks.items():
            limited_items = normalize_block_items(items[:BMC_MAX_ITEMS])
            denom = max(len(limited_items), 1)

            item_scores = []
            verified_items_list = []

            for idx, item in enumerate(limited_items):
                if item and item.lower() not in ['not available', 'no data', 'n/a', 'none']:
                    is_verified, score = self.verify_claim(item, company_name)
                    position_factor = (idx + 1) / denom * 0.02  # hasta 2% variación
                    length_factor = min(len(item) / 100.0, 0.03)  # hasta 3% variación
                    adjusted_score = min(score + position_factor + length_factor, 1.0)
                    item_scores.append(adjusted_score)
                    verified_items_list.append((item, adjusted_score, is_verified))
                else:
                    item_scores.append(0.0)
                    verified_items_list.append((item, 0.0, False))

            # Si el LLM devolvió más items que BMC_MAX_ITEMS, prioriza los verificados.
            if len(items) > BMC_MAX_ITEMS:
                item_score_pairs = []
                full_denom = max(len(items), 1)
                for idx, item in enumerate(items):
                    if item and item.lower() not in ['not available', 'no data', 'n/a', 'none']:
                        _, base_score = self.verify_claim(item, company_name)
                        position_factor = (idx + 1) / full_denom * 0.02
                        length_factor = min(len(item) / 100.0, 0.03)
                        adjusted_score = min(base_score + position_factor + length_factor, 1.0)
                        item_score_pairs.append((item, adjusted_score))
                    else:
                        item_score_pairs.append((item, 0.0))

                item_score_pairs.sort(key=lambda x: x[1], reverse=True)
                limited_items = [item for item, _ in item_score_pairs[:BMC_MAX_ITEMS]]
                item_scores = [score for _, score in item_score_pairs[:BMC_MAX_ITEMS]]

            limited_items = normalize_block_items(limited_items)
            verified_blocks[block_name] = limited_items

            if item_scores:
                block_reliability = sum(item_scores) / len(item_scores)
                verified_count = sum(1 for score in item_scores if score > 0)
                variation = (verified_count / max(len(item_scores), 1)) * 0.05
                reliability_scores[block_name] = min(block_reliability + variation, 1.0)
            else:
                reliability_scores[block_name] = 0.0

        # Reconstruct output string
        block_names = {
            'value_propositions': 'Value Propositions',
            'customer_segments': 'Customer Segments',
            'channels': 'Channels',
            'customer_relationships': 'Customer Relationships',
            'revenue_streams': 'Revenue Streams',
            'key_resources': 'Key Resources',
            'key_activities': 'Key Activities',
            'key_partnerships': 'Key Partnerships',
            'cost_structure': 'Cost Structure'
        }
        
        output_parts = []
        for internal_key, display_name in block_names.items():
            items = verified_blocks.get(internal_key, ['Not available'] * BMC_MIN_ITEMS)
            output_parts.append(f"{display_name}: {', '.join(items)}")
        
        bmc_data['output'] = '; '.join(output_parts) + ';'
        bmc_data['reliability_scores'] = reliability_scores
        bmc_data['overall_reliability'] = sum(reliability_scores.values()) / len(reliability_scores) if reliability_scores else 0.0
        
        return bmc_data
    
    def retrieve_business_model(self, query: str, reference_models: Optional[List[str]] = None) -> Optional[Dict[str, str]]:
        """
        Complete workflow: extract company name, search, and extract business model.
        Uses reference models from database as structural templates.
        
        Args:
            query: User query string
            reference_models: Optional list of similar business model texts from database to use as templates
            
        Returns:
            Business model dictionary or None if retrieval fails
        """
        # Extract company name from query
        company_name = self.extract_company_name(query)
        
        if not company_name:
            logger.info("Could not extract company name from query")
            return None
        
        logger.info(f"🔍 Retrieving business model for: {company_name}")
        
        # Search for business model information from internet
        search_results = self.search_business_model(company_name)
        
        if not search_results:
            logger.warning(f"No search results found for {company_name}")
            return None
        
        # Extract structured business model using reference models as templates
        bmc_data = self.extract_business_model_from_search(company_name, search_results, reference_models)
        
        if bmc_data:
            logger.info(f"✅ Successfully retrieved and structured business model for {company_name}")
        else:
            logger.warning(f"Failed to extract business model for {company_name}")
        
        return bmc_data

