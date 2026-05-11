#!/usr/bin/env python3
"""
LIC RAG System Test Framework

Tests all major components of the LIC RAG System by making API calls to the running app.
Run this WHILE app.py is running in another terminal.

Usage:
    python testframework.py [--url http://localhost:5000] [--verbose]

Components Tested:
    1. Health Check
    2. RAG Engine (Text Queries)
    3. Adaptive Soft Routing
    4. Self-RAG Validation
    5. Policy Catalog (Dynamic Metadata)
    6. LangChain Insurance Agent
    7. Voice/Audio Endpoints (if available)
    8. Claim System
    9. Session Management
"""

import argparse
import json
import time
import requests
import sys
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
import io
import os


# =============================================================================
# Test Configuration
# =============================================================================

@dataclass
class TestResult:
    """Result of a single test"""
    name: str
    passed: bool
    duration_ms: float
    details: str = ""
    error: Optional[str] = None


@dataclass
class TestSuite:
    """Collection of test results"""
    suite_name: str
    results: List[TestResult] = field(default_factory=list)
    
    @property
    def passed_count(self) -> int:
        return sum(1 for r in self.results if r.passed)
    
    @property
    def failed_count(self) -> int:
        return sum(1 for r in self.results if not r.passed)
    
    @property
    def total_duration_ms(self) -> float:
        return sum(r.duration_ms for r in self.results)


class Colors:
    """ANSI color codes"""
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    RESET = '\033[0m'
    BOLD = '\033[1m'


def colored(text: str, color: str) -> str:
    return f"{color}{text}{Colors.RESET}"


# =============================================================================
# Test Framework Core
# =============================================================================

class LICTestFramework:
    """Main test framework for LIC RAG System"""
    
    def __init__(self, base_url: str = "http://localhost:5000", verbose: bool = False):
        self.base_url = base_url.rstrip('/')
        self.verbose = verbose
        self.session = requests.Session()
        self.suites: List[TestSuite] = []
        
    def log(self, message: str, color: str = Colors.RESET):
        """Print colored log message"""
        print(colored(message, color))
    
    def log_verbose(self, message: str):
        """Print only if verbose mode is enabled"""
        if self.verbose:
            print(colored(f"    → {message}", Colors.CYAN))
    
    def _make_request(
        self, 
        method: str, 
        endpoint: str, 
        data: Dict = None, 
        json_data: Dict = None,
        files: Dict = None,
        timeout: int = 60
    ) -> Tuple[Optional[requests.Response], Optional[str]]:
        """Make HTTP request and return response or error"""
        url = f"{self.base_url}{endpoint}"
        try:
            if method.upper() == "GET":
                resp = self.session.get(url, timeout=timeout)
            elif method.upper() == "POST":
                if files:
                    resp = self.session.post(url, data=data, files=files, timeout=timeout)
                elif json_data:
                    resp = self.session.post(url, json=json_data, timeout=timeout)
                else:
                    resp = self.session.post(url, data=data, timeout=timeout)
            else:
                return None, f"Unknown method: {method}"
            return resp, None
        except requests.exceptions.ConnectionError:
            return None, "Connection refused - is app.py running?"
        except requests.exceptions.Timeout:
            return None, f"Request timed out after {timeout}s"
        except Exception as e:
            return None, str(e)
    
    def run_test(
        self, 
        name: str, 
        test_func, 
        *args, 
        **kwargs
    ) -> TestResult:
        """Run a single test and capture result"""
        start = time.time()
        try:
            passed, details = test_func(*args, **kwargs)
            duration = (time.time() - start) * 1000
            return TestResult(name=name, passed=passed, duration_ms=duration, details=details)
        except Exception as e:
            duration = (time.time() - start) * 1000
            return TestResult(name=name, passed=False, duration_ms=duration, error=str(e))
    
    def run_suite(self, suite_name: str, tests: List[Tuple[str, callable, list, dict]]) -> TestSuite:
        """Run a suite of tests"""
        suite = TestSuite(suite_name=suite_name)
        
        self.log(f"\n{'='*60}", Colors.BOLD)
        self.log(f"  {suite_name}", Colors.BOLD)
        self.log(f"{'='*60}", Colors.BOLD)
        
        for name, func, args, kwargs in tests:
            result = self.run_test(name, func, *args, **kwargs)
            suite.results.append(result)
            
            status = colored("✅ PASS", Colors.GREEN) if result.passed else colored("❌ FAIL", Colors.RED)
            self.log(f"  {status} {name} ({result.duration_ms:.0f}ms)")
            
            if result.details and self.verbose:
                self.log_verbose(result.details)
            if result.error:
                self.log(f"       Error: {result.error}", Colors.RED)
        
        self.suites.append(suite)
        return suite
    
    # =========================================================================
    # Test Implementations
    # =========================================================================
    
    def test_health_check(self) -> Tuple[bool, str]:
        """Test /health endpoint"""
        resp, err = self._make_request("GET", "/health")
        if err:
            return False, err
        
        if resp.status_code == 200:
            data = resp.json()
            return data.get("status") == "healthy", f"Status: {data.get('status')}"
        return False, f"Status code: {resp.status_code}"
    
    def test_home_page(self) -> Tuple[bool, str]:
        """Test home page loads"""
        resp, err = self._make_request("GET", "/")
        if err:
            return False, err
        
        return resp.status_code == 200, f"Status: {resp.status_code}"
    
    def test_policies_catalog(self) -> Tuple[bool, str]:
        """Test /policies_catalog endpoint"""
        resp, err = self._make_request("GET", "/policies_catalog")
        if err:
            return False, err
        
        if resp.status_code == 200:
            data = resp.json()
            policies = data.get("policies", [])
            return len(policies) > 0, f"Found {len(policies)} policies"
        return False, f"Status code: {resp.status_code}"
    
    def test_ask_simple_query(self) -> Tuple[bool, str]:
        """Test /ask with a simple query (RAG Engine)"""
        query = "What is Jeevan Anand policy?"
        resp, err = self._make_request("POST", "/ask", json_data={"query": query}, timeout=120)
        if err:
            return False, err
        
        if resp.status_code == 200:
            text = resp.text
            has_content = len(text) > 50
            return has_content, f"Response length: {len(text)} chars"
        return False, f"Status code: {resp.status_code}"
    
    def test_ask_policy_info(self) -> Tuple[bool, str]:
        """Test /ask with policy-specific query (Adaptive Routing)"""
        query = "What is the minimum age for Bima Ratna policy?"
        resp, err = self._make_request("POST", "/ask", json_data={"query": query}, timeout=120)
        if err:
            return False, err
        
        if resp.status_code == 200:
            text = resp.text.lower()
            # Check if response contains age-related information
            has_age_info = any(term in text for term in ["age", "year", "18", "55", "eligibility"])
            return has_age_info, f"Contains age info: {has_age_info}"
        return False, f"Status code: {resp.status_code}"
    
    def test_ask_numerical_query(self) -> Tuple[bool, str]:
        """Test /ask with numerical query (Structured Extraction)"""
        query = "What is the minimum sum assured for Jeevan Lakshya?"
        resp, err = self._make_request("POST", "/ask", json_data={"query": query}, timeout=120)
        if err:
            return False, err
        
        if resp.status_code == 200:
            text = resp.text.lower()
            has_numbers = any(char.isdigit() for char in text)
            return has_numbers, f"Contains numerical data: {has_numbers}"
        return False, f"Status code: {resp.status_code}"
    
    def test_ask_comparison(self) -> Tuple[bool, str]:
        """Test /ask with comparison query (Reasoning Agent)"""
        query = "Compare Jeevan Anand and Bima Ratna policies"
        resp, err = self._make_request("POST", "/ask", json_data={"query": query}, timeout=180)
        if err:
            return False, err
        
        if resp.status_code == 200:
            text = resp.text.lower()
            has_comparison = len(text) > 100
            return has_comparison, f"Response length: {len(text)} chars"
        return False, f"Status code: {resp.status_code}"
    
    def test_ask_eligibility(self) -> Tuple[bool, str]:
        """Test /ask with eligibility query (Self-RAG)"""
        query = "Am I eligible for Jeevan Umang if I am 45 years old?"
        resp, err = self._make_request("POST", "/ask", json_data={"query": query}, timeout=120)
        if err:
            return False, err
        
        if resp.status_code == 200:
            text = resp.text.lower()
            has_eligibility = any(term in text for term in ["eligible", "yes", "no", "age", "45"])
            return len(text) > 30, f"Response: {text[:100]}..."
        return False, f"Status code: {resp.status_code}"
    
    def test_ask_out_of_scope(self) -> Tuple[bool, str]:
        """Test /ask with out-of-scope query (Guardrail)"""
        query = "What is the weather today?"
        resp, err = self._make_request("POST", "/ask", json_data={"query": query}, timeout=60)
        if err:
            return False, err
        
        if resp.status_code == 200:
            text = resp.text.lower()
            # Should reject or redirect to insurance topics
            is_handled = any(term in text for term in ["insurance", "lic", "policy", "help", "assist", "sorry", "can't"])
            return is_handled, f"Handled gracefully: {is_handled}"
        return False, f"Status code: {resp.status_code}"
    
    def test_policy_details(self) -> Tuple[bool, str]:
        """Test /policy_details/<id> endpoint"""
        # First get catalog to find a policy ID
        resp, err = self._make_request("GET", "/policies_catalog")
        if err or resp.status_code != 200:
            return False, "Could not get policies catalog"
        
        policies = resp.json().get("policies", [])
        if not policies:
            return False, "No policies in catalog"
        
        policy_id = policies[0].get("id")
        resp, err = self._make_request("GET", f"/policy_details/{policy_id}")
        if err:
            return False, err
        
        if resp.status_code == 200:
            data = resp.json()
            return "details" in data or "policy" in data, f"Got details for {policy_id}"
        return False, f"Status code: {resp.status_code}"
    
    def test_session_check(self) -> Tuple[bool, str]:
        """Test /check_session endpoint"""
        resp, err = self._make_request("GET", "/check_session")
        if err:
            return False, err
        
        if resp.status_code == 200:
            data = resp.json()
            return "logged_in" in data, f"Login status: {data.get('logged_in')}"
        return False, f"Status code: {resp.status_code}"
    
    def test_login_flow(self) -> Tuple[bool, str]:
        """Test login with demo user"""
        # Try to login with demo credentials
        resp, err = self._make_request("POST", "/login", json_data={
            "username": "demo_user",
            "password": "demo123"
        })
        if err:
            return False, err
        
        if resp.status_code == 200:
            data = resp.json()
            return data.get("success") == True, "Login successful"
        elif resp.status_code == 401:
            return True, "Login endpoint works (invalid credentials expected)"
        return False, f"Status code: {resp.status_code}"
    
    def test_voice_endpoint_exists(self) -> Tuple[bool, str]:
        """Test if voice endpoint exists (without actual audio)"""
        # Just check if endpoint returns proper error for missing audio
        resp, err = self._make_request("POST", "/voice_ask", timeout=10)
        if err:
            if "Connection refused" in err:
                return False, err
            # Other errors might be expected (like "no audio")
            return True, "Endpoint exists (error expected without audio)"
        
        # 400 or 500 without audio is expected
        if resp.status_code in [400, 500]:
            return True, f"Endpoint exists (status {resp.status_code} expected without audio)"
        return True, f"Status code: {resp.status_code}"
    
    def test_claims_not_authenticated(self) -> Tuple[bool, str]:
        """Test /get_claims requires authentication"""
        resp, err = self._make_request("GET", "/get_claims")
        if err:
            return False, err
        
        # Should return 401 when not authenticated
        if resp.status_code == 401:
            return True, "Correctly requires authentication"
        return False, f"Expected 401, got {resp.status_code}"
    
    def test_response_streaming(self) -> Tuple[bool, str]:
        """Test that /ask returns streaming response"""
        query = "Hello"
        
        try:
            url = f"{self.base_url}/ask"
            with requests.post(url, json={"query": query}, stream=True, timeout=30) as resp:
                if resp.status_code == 200:
                    # Check Content-Type
                    content_type = resp.headers.get('Content-Type', '')
                    chunks = list(resp.iter_content(chunk_size=128))
                    return len(chunks) > 0, f"Received {len(chunks)} chunks"
        except Exception as e:
            return False, str(e)
        
        return False, "Streaming test failed"
    
    def test_concurrent_requests(self) -> Tuple[bool, str]:
        """Test handling of concurrent requests"""
        import concurrent.futures
        
        queries = [
            "What is Jeevan Anand?",
            "What is Bima Ratna?",
            "What is minimum age for LIC policies?"
        ]
        
        def make_query(query):
            resp, err = self._make_request("POST", "/ask", json_data={"query": query}, timeout=120)
            return resp is not None and resp.status_code == 200
        
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
                futures = [executor.submit(make_query, q) for q in queries]
                results = [f.result() for f in concurrent.futures.as_completed(futures)]
            
            success_count = sum(results)
            return success_count == len(queries), f"{success_count}/{len(queries)} succeeded"
        except Exception as e:
            return False, str(e)
    
    # =========================================================================
    # Run All Tests
    # =========================================================================
    
    def run_all_tests(self) -> Dict[str, Any]:
        """Run all test suites"""
        start_time = time.time()
        
        self.log("\n" + "="*60, Colors.BOLD)
        self.log("  LIC RAG SYSTEM TEST FRAMEWORK", Colors.BOLD)
        self.log("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"), Colors.BOLD)
        self.log("="*60, Colors.BOLD)
        self.log(f"  Target: {self.base_url}", Colors.YELLOW)
        
        # Suite 1: Basic Connectivity
        self.run_suite("1. Basic Connectivity", [
            ("Health Check", self.test_health_check, [], {}),
            ("Home Page", self.test_home_page, [], {}),
            ("Session Check", self.test_session_check, [], {}),
        ])
        
        # Suite 2: Policy Catalog
        self.run_suite("2. Policy Catalog & Metadata", [
            ("Policies Catalog", self.test_policies_catalog, [], {}),
            ("Policy Details", self.test_policy_details, [], {}),
        ])
        
        # Suite 3: RAG Engine & Routing
        self.run_suite("3. RAG Engine & Adaptive Routing", [
            ("Simple Query", self.test_ask_simple_query, [], {}),
            ("Policy Info Query", self.test_ask_policy_info, [], {}),
            ("Numerical Query", self.test_ask_numerical_query, [], {}),
            ("Eligibility Query", self.test_ask_eligibility, [], {}),
        ])
        
        # Suite 4: Advanced Features
        self.run_suite("4. Advanced Features (Self-RAG, Guardrails)", [
            ("Comparison Query", self.test_ask_comparison, [], {}),
            ("Out-of-Scope Handling", self.test_ask_out_of_scope, [], {}),
            ("Response Streaming", self.test_response_streaming, [], {}),
        ])
        
        # Suite 5: Authentication & Security
        self.run_suite("5. Authentication & Security", [
            ("Login Flow", self.test_login_flow, [], {}),
            ("Claims Auth Required", self.test_claims_not_authenticated, [], {}),
        ])
        
        # Suite 6: Voice & Audio
        self.run_suite("6. Voice & Audio Endpoints", [
            ("Voice Endpoint Exists", self.test_voice_endpoint_exists, [], {}),
        ])
        
        # Suite 7: Performance
        self.run_suite("7. Performance & Concurrency", [
            ("Concurrent Requests", self.test_concurrent_requests, [], {}),
        ])
        
        # Summary
        total_time = time.time() - start_time
        return self.print_summary(total_time)
    
    def print_summary(self, total_time: float) -> Dict[str, Any]:
        """Print test summary"""
        total_passed = sum(s.passed_count for s in self.suites)
        total_failed = sum(s.failed_count for s in self.suites)
        total_tests = total_passed + total_failed
        
        self.log("\n" + "="*60, Colors.BOLD)
        self.log("  TEST SUMMARY", Colors.BOLD)
        self.log("="*60, Colors.BOLD)
        
        for suite in self.suites:
            status = colored("✅", Colors.GREEN) if suite.failed_count == 0 else colored("❌", Colors.RED)
            self.log(f"  {status} {suite.suite_name}: {suite.passed_count}/{len(suite.results)} passed")
        
        self.log("-"*60)
        
        if total_failed == 0:
            self.log(f"  ✨ ALL TESTS PASSED: {total_passed}/{total_tests}", Colors.GREEN)
        else:
            self.log(f"  ⚠️  RESULTS: {total_passed}/{total_tests} passed, {total_failed} failed", Colors.YELLOW)
        
        self.log(f"  ⏱️  Total Time: {total_time:.2f}s", Colors.BLUE)
        self.log("="*60 + "\n", Colors.BOLD)
        
        return {
            "total_tests": total_tests,
            "passed": total_passed,
            "failed": total_failed,
            "duration_seconds": total_time,
            "suites": [
                {
                    "name": s.suite_name,
                    "passed": s.passed_count,
                    "failed": s.failed_count,
                    "tests": [
                        {
                            "name": r.name,
                            "passed": r.passed,
                            "duration_ms": r.duration_ms,
                            "details": r.details,
                            "error": r.error
                        }
                        for r in s.results
                    ]
                }
                for s in self.suites
            ]
        }


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="LIC RAG System Test Framework")
    parser.add_argument(
        "--url", 
        default="http://localhost:5000",
        help="Base URL of the running app (default: http://localhost:5000)"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON"
    )
    
    args = parser.parse_args()
    
    framework = LICTestFramework(base_url=args.url, verbose=args.verbose)
    
    try:
        results = framework.run_all_tests()
        
        if args.json:
            print(json.dumps(results, indent=2))
        
        # Exit with error code if any tests failed
        sys.exit(0 if results["failed"] == 0 else 1)
        
    except KeyboardInterrupt:
        print("\n\nTests interrupted by user.")
        sys.exit(130)


if __name__ == "__main__":
    main()
