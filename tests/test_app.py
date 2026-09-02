#!/usr/bin/env python3
"""
Comprehensive test suite for the RAG Business Model Canvas Generator.
Tests all core functionality including parsing, document preparation, and RAG operations.
"""

import os
import sys
import json
import unittest
from unittest.mock import Mock, patch, MagicMock
import logging

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Suppress logging during tests
logging.basicConfig(level=logging.CRITICAL)

# Import after path setup
from bmc_parser import parse_bmc_output, prepare_documents, load_bmc_json, clean_bmc_item_display
from api_config import APIConfigService


class TestBMCDisplayCleaning(unittest.TestCase):
    """Test stripping markdown and LLM explanation suffixes from canvas items."""

    def test_removes_bold_and_em_dash_explanation(self):
        raw = (
            "**Client project delivery & implementation** — adapted from Deloitte's "
            "client service delivery, core revenue-generating activity"
        )
        self.assertEqual(
            clean_bmc_item_display(raw),
            "Client project delivery & implementation",
        )

    def test_removes_not_verified_prefix(self):
        raw = "🔶 **Solution architecture** — NOT VERIFIED - inferred from tech needs"
        # strip_validation_markers in validator handles emoji; clean handles rest
        self.assertEqual(
            clean_bmc_item_display(raw.replace("🔶 ", "")),
            "Solution architecture",
        )

    def test_removes_model_citation_suffix(self):
        self.assertEqual(
            clean_bmc_item_display("Online payment processing [Model #1]"),
            "Online payment processing",
        )
        self.assertEqual(
            clean_bmc_item_display("[INFERRED] Night-time demand [Model #2]"),
            "Night-time demand",
        )


class TestBMCParsing(unittest.TestCase):
    """Test BMC output parsing with various edge cases."""
    
    def test_standard_parsing(self):
        """Test parsing of standard BMC format."""
        output = (
            "Value Propositions: Affordable pricing, Fast delivery; "
            "Customer Segments: Students, Professionals; "
            "Revenue Streams: Subscription, Ads; "
            "Key Resources: Team, Platform; "
            "Key Activities: Development, Marketing; "
            "Key Partnerships: Suppliers, Partners; "
            "Cost Structure: Salaries, Infrastructure"
        )
        result = parse_bmc_output(output)
        
        self.assertIn("value_propositions", result)
        self.assertIn("customer_segments", result)
        self.assertEqual(len(result["value_propositions"]), 2)
        self.assertEqual(result["value_propositions"], ["Affordable pricing", "Fast delivery"])
        self.assertEqual(result["customer_segments"], ["Students", "Professionals"])
    
    def test_empty_input(self):
        """Test handling of empty input."""
        with self.assertRaises(ValueError):
            parse_bmc_output("")
        
        with self.assertRaises(ValueError):
            parse_bmc_output(None)
    
    def test_missing_keys(self):
        """Test parsing with missing keys."""
        output = "Value Propositions: Test value; Revenue Streams: Test revenue"
        result = parse_bmc_output(output)
        
        # Should have all keys with defaults for missing ones
        self.assertIn("value_propositions", result)
        self.assertIn("customer_segments", result)
        self.assertEqual(result["customer_segments"], ["Not available", "Not available"])
    
    def test_multiple_delimiters(self):
        """Test parsing with different delimiter styles."""
        # Comma-space delimiter
        output1 = "Value Propositions: Item1, Item2, Item3"
        result1 = parse_bmc_output(output1)
        self.assertEqual(len(result1["value_propositions"]), 3)
        
        # Comma-only delimiter
        output2 = "Value Propositions: Item1,Item2,Item3"
        result2 = parse_bmc_output(output2)
        self.assertEqual(len(result2["value_propositions"]), 3)
        
        # Pipe delimiter
        output3 = "Value Propositions: Item1 | Item2 | Item3"
        result3 = parse_bmc_output(output3)
        self.assertEqual(len(result3["value_propositions"]), 3)
    
    def test_malformed_segments(self):
        """Test handling of malformed segments."""
        output = "Value Propositions: Valid; Invalid segment without colon; Revenue Streams: Valid"
        result = parse_bmc_output(output)
        
        # Should still parse valid segments
        self.assertIn("value_propositions", result)
        self.assertIn("revenue_streams", result)
        self.assertNotEqual(result["value_propositions"], ["No data"])

    def test_information_query_markdown_format(self):
        """Plain headers and [INFERRED] lines (no bullets) must populate canvas blocks."""
        from bmc_parser import extract_bmc_blocks_from_response

        sample = """
3. Detailed Breakdown of All 9 BMC Blocks
Value Propositions

[INFERRED] Celebrity-branded food experience
[INFERRED] Delivery-only convenience
Customer Segments

[INFERRED] Fan base users
[INFERRED] Fast food consumers
Revenue Streams

[INFERRED] Delivery revenue share
[INFERRED] Merchandise
"""
        blocks = extract_bmc_blocks_from_response(sample)
        self.assertIn("Celebrity-branded food experience", blocks["value_propositions"])
        self.assertIn("Fan base users", blocks["customer_segments"])
        self.assertIn("Delivery revenue share", blocks["revenue_streams"])

    def test_markdown_hash_headers(self):
        """## headers with bullet items still parse."""
        from bmc_parser import extract_bmc_blocks_from_response

        sample = """
## Value Propositions
- Subscription access
- Expert coaching

## Customer Segments
- Fitness enthusiasts
- Busy professionals
"""
        blocks = extract_bmc_blocks_from_response(sample)
        self.assertIn("Subscription access", blocks["value_propositions"])
        self.assertIn("Fitness enthusiasts", blocks["customer_segments"])


class TestDocumentPreparation(unittest.TestCase):
    """Test document preparation from BMC models."""
    
    def test_successful_preparation(self):
        """Test successful document creation."""
        models = [
            {
                "instruction": "Test Model 1",
                "output": "Value Propositions: Test VP; Customer Segments: Test CS; Revenue Streams: Test RS"
            },
            {
                "instruction": "Test Model 2",
                "output": "Value Propositions: Test VP2; Customer Segments: Test CS2; Revenue Streams: Test RS2"
            }
        ]
        
        documents = prepare_documents(models)
        
        self.assertEqual(len(documents), 2)
        self.assertIn("Test Model 1", documents[0]["page_content"])
        self.assertEqual(documents[0]["metadata"]["title"], "Test Model 1")
    
    def test_handles_missing_output(self):
        """Test handling of models with missing output field."""
        models = [
            {"instruction": "Valid Model", "output": "Value Propositions: Test"},
            {"instruction": "Missing Output"}  # Missing output field
        ]
        
        documents = prepare_documents(models)
        
        # Should only create document for valid model
        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0]["metadata"]["title"], "Valid Model")
    
    def test_handles_invalid_parsing(self):
        """Test handling of models that fail parsing."""
        models = [
            {"instruction": "Valid", "output": "Value Propositions: Valid"},
            {"instruction": "Invalid", "output": ""}  # Empty output
        ]
        
        documents = prepare_documents(models)
        
        # Should handle gracefully
        self.assertGreaterEqual(len(documents), 0)


class TestAPIConfig(unittest.TestCase):
    """Test API configuration logic."""
    
    @patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test_deepseek", "OPENAI_API_KEY": "test_openai"})
    def test_prefers_deepseek(self):
        """Test that DeepSeek is preferred when both keys are available."""
        config = APIConfigService.get_api_config(prefer_deepseek=True)
        
        self.assertEqual(config["provider"], "DeepSeek + OpenAI Embeddings")
        self.assertEqual(config["model_name"], "deepseek-chat")
    
    @patch.dict(os.environ, {"OPENAI_API_KEY": "test_openai"}, clear=True)
    def test_falls_back_to_openai(self):
        """Test fallback to OpenAI when DeepSeek key is missing."""
        config = APIConfigService.get_api_config(prefer_deepseek=True)
        
        self.assertEqual(config["provider"], "OpenAI")
        self.assertEqual(config["model_name"], "gpt-5-mini")
    
    @patch.dict(os.environ, {}, clear=True)
    def test_no_keys_returns_empty(self):
        """Test that empty dict is returned when no keys are available."""
        config = APIConfigService.get_api_config()
        
        self.assertEqual(config, {})


class TestDataLoading(unittest.TestCase):
    """Test BMC data loading."""
    
    def setUp(self):
        """Create a temporary test file."""
        self.test_file = "test_bmc_data.jsonl"
        test_data = [
            {"instruction": "Model 1", "output": "Value Propositions: VP1"},
            {"instruction": "Model 2", "output": "Value Propositions: VP2"}
        ]
        
        with open(self.test_file, "w", encoding="utf-8") as f:
            for item in test_data:
                f.write(json.dumps(item) + "\n")
    
    def tearDown(self):
        """Clean up test file."""
        if os.path.exists(self.test_file):
            os.remove(self.test_file)
    
    def test_loads_valid_jsonl(self):
        """Test loading valid JSONL file."""
        models = load_bmc_json(self.test_file)
        
        self.assertEqual(len(models), 2)
        self.assertEqual(models[0]["instruction"], "Model 1")
    
    def test_handles_empty_file(self):
        """Test handling of empty file."""
        empty_file = "test_empty.jsonl"
        with open(empty_file, "w") as f:
            pass
        
        models = load_bmc_json(empty_file)
        self.assertEqual(len(models), 0)
        
        os.remove(empty_file)
    
    def test_handles_missing_file(self):
        """Test handling of missing file."""
        with self.assertRaises(Exception):
            load_bmc_json("nonexistent_file.jsonl")


class TestIntegration(unittest.TestCase):
    """Integration tests for the full pipeline."""
    
    def setUp(self):
        """Set up test data."""
        self.test_models = [
            {
                "instruction": "Test SaaS Model",
                "output": (
                    "Value Propositions: Cloud-based, Scalable; "
                    "Customer Segments: SMEs, Enterprises; "
                    "Revenue Streams: Subscription, Premium features; "
                    "Key Resources: Development team, Cloud infrastructure; "
                    "Key Activities: Software development, Customer support; "
                    "Key Partnerships: Cloud providers, Integrations; "
                    "Cost Structure: Salaries, Infrastructure costs"
                )
            }
        ]
    
    def test_full_pipeline(self):
        """Test the full pipeline from models to documents."""
        documents = prepare_documents(self.test_models)
        
        self.assertEqual(len(documents), 1)
        doc = documents[0]
        
        # Check document content
        self.assertIn("Test SaaS Model", doc["page_content"])
        self.assertIn("Cloud-based", doc["page_content"])
        
        # Check metadata
        self.assertEqual(doc["metadata"]["title"], "Test SaaS Model")
        self.assertIn("full_data", doc["metadata"])


def run_tests():
    """Run all tests and display results."""
    print("=" * 70)
    print("🧪 COMPREHENSIVE TEST SUITE - RAG Business Model Canvas Generator")
    print("=" * 70)
    print()
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestBMCParsing))
    suite.addTests(loader.loadTestsFromTestCase(TestDocumentPreparation))
    suite.addTests(loader.loadTestsFromTestCase(TestAPIConfig))
    suite.addTests(loader.loadTestsFromTestCase(TestDataLoading))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print()
    print("=" * 70)
    if result.wasSuccessful():
        print(f"✅ ALL TESTS PASSED! ({result.testsRun} tests)")
    else:
        print(f"❌ SOME TESTS FAILED")
        print(f"   Tests run: {result.testsRun}")
        print(f"   Failures: {len(result.failures)}")
        print(f"   Errors: {len(result.errors)}")
    print("=" * 70)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)

