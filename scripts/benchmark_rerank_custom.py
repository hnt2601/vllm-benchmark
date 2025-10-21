#!/usr/bin/env python3
"""
Custom benchmark script for rerank endpoints.
Supports both Jina AI and Cohere rerank API formats.
"""

import asyncio
import json
import time
import aiohttp
import argparse
import numpy as np
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import random
from datasets import load_dataset


@dataclass
class RerankResult:
    """Results from a single rerank request."""
    success: bool
    latency: float
    num_documents: int
    error: str = ""


class RerankBenchmark:
    def __init__(
        self,
        host: str,
        port: int,
        model: str,
        endpoint: str = "/v1/rerank",
        num_prompts: int = 100,
        request_rate: float = float('inf'),
        num_documents_per_query: int = 10,
        seed: int = 12345,
        dataset_name: Optional[str] = None,
        dataset_split: str = "train",
    ):
        self.host = host
        self.port = port
        self.model = model
        self.endpoint = endpoint
        self.num_prompts = num_prompts
        self.request_rate = request_rate
        self.num_documents_per_query = num_documents_per_query
        self.url = f"http://{host}:{port}{endpoint}"
        self.dataset_name = dataset_name
        
        random.seed(seed)
        np.random.seed(seed)
        
        # Load dataset if specified
        if dataset_name:
            print(f"Loading dataset: {dataset_name}")
            try:
                self.dataset = load_dataset(dataset_name, split=dataset_split)
                print(f"Loaded {len(self.dataset)} examples from {dataset_name}")
                
                # Extract queries and passages
                self.queries = []
                self.passages_pool = []
                
                # Debug: print first item structure
                if len(self.dataset) > 0:
                    first_item = self.dataset[0]
                    print(f"Dataset item structure: {list(first_item.keys())}")
                    # Print sample values
                    for key in list(first_item.keys())[:5]:  # Limit to first 5 keys
                        value = first_item[key]
                        if isinstance(value, str):
                            print(f"  {key}: {value[:100]}..." if len(value) > 100 else f"  {key}: {value}")
                        elif isinstance(value, list):
                            print(f"  {key}: [list with {len(value)} items]")
                            if len(value) > 0:
                                sample = str(value[0])
                                print(f"    Sample: {sample[:80]}..." if len(sample) > 80 else f"    Sample: {sample}")
                        else:
                            print(f"  {key}: {value}")
                
                for item in self.dataset:
                    # Try different dataset formats
                    if 'query' in item:
                        # Standard query-based format (sentence-transformers format)
                        query_text = item['query']
                        if query_text and query_text.strip():
                            self.queries.append(query_text)
                        
                        # Add positive passages (try multiple field names)
                        for pos_field in ['positive', 'pos', 'positives']:
                            if pos_field in item:
                                if isinstance(item[pos_field], list):
                                    self.passages_pool.extend([p for p in item[pos_field] if p and isinstance(p, str) and p.strip()])
                                elif isinstance(item[pos_field], str) and item[pos_field].strip():
                                    self.passages_pool.append(item[pos_field])
                        
                        # Add negative passages (try multiple field names)
                        for neg_field in ['negative', 'neg', 'negatives']:
                            if neg_field in item:
                                if isinstance(item[neg_field], list):
                                    self.passages_pool.extend([n for n in item[neg_field] if n and isinstance(n, str) and n.strip()])
                                elif isinstance(item[neg_field], str) and item[neg_field].strip():
                                    self.passages_pool.append(item[neg_field])
                        
                        # Try 'corpus' or 'passages' or 'documents' fields
                        for passage_field in ['corpus', 'passages', 'documents', 'text', 'context']:
                            if passage_field in item:
                                if isinstance(item[passage_field], list):
                                    self.passages_pool.extend([p for p in item[passage_field] if p and isinstance(p, str) and p.strip()])
                                elif isinstance(item[passage_field], str) and item[passage_field].strip():
                                    self.passages_pool.append(item[passage_field])
                    
                    elif 'question' in item:
                        # Question-answer format
                        question_text = item['question']
                        if question_text and question_text.strip():
                            self.queries.append(question_text)
                        
                        # Try various answer field names
                        for ans_field in ['answer', 'answers', 'response', 'text']:
                            if ans_field in item:
                                if isinstance(item[ans_field], list):
                                    self.passages_pool.extend([a for a in item[ans_field] if a and isinstance(a, str) and a.strip()])
                                elif isinstance(item[ans_field], str) and item[ans_field].strip():
                                    self.passages_pool.append(item[ans_field])
                
                # Print counts before deduplication
                print(f"Extracted {len(self.queries)} queries and {len(self.passages_pool)} passages (before deduplication)")
                
                # Remove duplicates while preserving order
                seen_queries = set()
                unique_queries = []
                for q in self.queries:
                    if q not in seen_queries:
                        seen_queries.add(q)
                        unique_queries.append(q)
                self.queries = unique_queries
                
                seen_passages = set()
                unique_passages = []
                for p in self.passages_pool:
                    if p not in seen_passages:
                        seen_passages.add(p)
                        unique_passages.append(p)
                self.passages_pool = unique_passages
                
                print(f"After deduplication: {len(self.queries)} unique queries and {len(self.passages_pool)} unique passages")
                
                # If we have queries but no passages, use queries as passages
                if len(self.queries) > 0 and len(self.passages_pool) == 0:
                    print(f"INFO: No passages found in dataset, using queries as candidate documents")
                    self.passages_pool = self.queries.copy()
                
                if len(self.queries) == 0 or len(self.passages_pool) == 0:
                    print(f"WARNING: Failed to extract queries/passages from dataset. Falling back to hardcoded samples.")
                    print(f"  Queries found: {len(self.queries)}, Passages found: {len(self.passages_pool)}")
                else:
                    print(f"Successfully loaded dataset with {len(self.queries)} queries and {len(self.passages_pool)} passages")
            
            except Exception as e:
                print(f"ERROR: Failed to load dataset '{dataset_name}': {e}")
        

    def generate_request_data(self) -> Dict[str, Any]:
        """Generate a single rerank request."""
        query = random.choice(self.queries)
        
        # Select random documents from the passages pool
        num_docs = min(self.num_documents_per_query, len(self.passages_pool))
        documents = random.sample(self.passages_pool, num_docs)
        
        # Jina AI / Cohere compatible format
        return {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": num_docs,  # Return all documents ranked
        }

    async def send_request(
        self,
        session: aiohttp.ClientSession,
        request_data: Dict[str, Any],
    ) -> RerankResult:
        """Send a single rerank request and measure latency."""
        start_time = time.perf_counter()
        
        try:
            async with session.post(
                self.url,
                json=request_data,
                timeout=aiohttp.ClientTimeout(total=60),
            ) as response:
                await response.json()
                
                if response.status == 200:
                    latency = time.perf_counter() - start_time
                    return RerankResult(
                        success=True,
                        latency=latency,
                        num_documents=len(request_data["documents"]),
                    )
                else:
                    error_text = await response.text()
                    return RerankResult(
                        success=False,
                        latency=time.perf_counter() - start_time,
                        num_documents=len(request_data["documents"]),
                        error=f"HTTP {response.status}: {error_text}",
                    )
        except Exception as e:
            return RerankResult(
                success=False,
                latency=time.perf_counter() - start_time,
                num_documents=len(request_data["documents"]),
                error=str(e),
            )

    async def run_benchmark(self) -> Dict[str, Any]:
        """Run the benchmark and collect results."""
        print(f"Starting benchmark:")
        print(f"  URL: {self.url}")
        print(f"  Model: {self.model}")
        print(f"  Number of prompts: {self.num_prompts}")
        print(f"  Request rate: {self.request_rate} req/s")
        print(f"  Documents per query: {self.num_documents_per_query}")
        print()

        results: List[RerankResult] = []
        
        async with aiohttp.ClientSession() as session:
            tasks = []
            start_time = time.perf_counter()
            
            for i in range(self.num_prompts):
                request_data = self.generate_request_data()
                task = self.send_request(session, request_data)
                tasks.append(task)
                
                # Rate limiting
                if not np.isinf(self.request_rate):
                    interval = 1.0 / self.request_rate
                    await asyncio.sleep(interval)
            
            # Wait for all requests to complete
            print(f"Waiting for {len(tasks)} requests to complete...")
            results = await asyncio.gather(*tasks)
            
            total_time = time.perf_counter() - start_time

        # Calculate statistics
        successful_results = [r for r in results if r.success]
        failed_results = [r for r in results if not r.success]
        
        if not successful_results:
            print("ERROR: All requests failed!")
            for r in failed_results[:5]:  # Show first 5 errors
                print(f"  {r.error}")
            return {}
        
        latencies = [r.latency for r in successful_results]
        
        stats = {
            "benchmark_config": {
                "url": self.url,
                "model": self.model,
                "num_prompts": self.num_prompts,
                "request_rate": self.request_rate,
                "num_documents_per_query": self.num_documents_per_query,
                "dataset_name": self.dataset_name if self.dataset_name else "hardcoded_samples",
            },
            "results": {
                "total_requests": len(results),
                "successful_requests": len(successful_results),
                "failed_requests": len(failed_results),
                "total_time": total_time,
                "request_throughput": len(successful_results) / total_time,
                "latency_mean": np.mean(latencies),
                "latency_median": np.median(latencies),
                "latency_p50": np.percentile(latencies, 50),
                "latency_p90": np.percentile(latencies, 90),
                "latency_p95": np.percentile(latencies, 95),
                "latency_p99": np.percentile(latencies, 99),
                "latency_min": np.min(latencies),
                "latency_max": np.max(latencies),
                "latency_std": np.std(latencies),
            }
        }
        
        # Print results
        print("\n" + "=" * 60)
        print("BENCHMARK RESULTS")
        print("=" * 60)
        print(f"Total requests: {stats['results']['total_requests']}")
        print(f"Successful: {stats['results']['successful_requests']}")
        print(f"Failed: {stats['results']['failed_requests']}")
        print(f"Total time: {stats['results']['total_time']:.2f}s")
        print(f"Request throughput: {stats['results']['request_throughput']:.2f} req/s")
        print()
        print("Latency (seconds):")
        print(f"  Mean: {stats['results']['latency_mean']:.4f}")
        print(f"  Median: {stats['results']['latency_median']:.4f}")
        print(f"  P50: {stats['results']['latency_p50']:.4f}")
        print(f"  P90: {stats['results']['latency_p90']:.4f}")
        print(f"  P95: {stats['results']['latency_p95']:.4f}")
        print(f"  P99: {stats['results']['latency_p99']:.4f}")
        print(f"  Min: {stats['results']['latency_min']:.4f}")
        print(f"  Max: {stats['results']['latency_max']:.4f}")
        print(f"  Std: {stats['results']['latency_std']:.4f}")
        print("=" * 60)
        
        if failed_results:
            print(f"\nFirst 5 errors:")
            for r in failed_results[:5]:
                print(f"  {r.error}")
        
        return stats


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark rerank endpoint performance"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="localhost",
        help="Server host",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Server port",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model name",
    )
    parser.add_argument(
        "--endpoint",
        type=str,
        default="/v1/rerank",
        help="Rerank endpoint path",
    )
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=100,
        help="Number of queries to send",
    )
    parser.add_argument(
        "--request-rate",
        type=float,
        default=float('inf'),
        help="Request rate (requests per second)",
    )
    parser.add_argument(
        "--num-documents",
        type=int,
        default=10,
        help="Number of documents per query",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=12345,
        help="Random seed",
    )
    parser.add_argument(
        "--result-filename",
        type=str,
        default=None,
        help="Path to save results JSON",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default=None,
        help="HuggingFace dataset name (e.g., 'sentence-transformers/natural-questions')",
    )
    parser.add_argument(
        "--dataset-split",
        type=str,
        default="train",
        help="Dataset split to use (default: train)",
    )
    
    args = parser.parse_args()
    
    benchmark = RerankBenchmark(
        host=args.host,
        port=args.port,
        model=args.model,
        endpoint=args.endpoint,
        num_prompts=args.num_prompts,
        request_rate=args.request_rate,
        num_documents_per_query=args.num_documents,
        seed=args.seed,
        dataset_name=args.dataset_name,
        dataset_split=args.dataset_split,
    )
    
    stats = asyncio.run(benchmark.run_benchmark())
    
    if args.result_filename and stats:
        with open(args.result_filename, 'w') as f:
            json.dump(stats, f, indent=2)
        print(f"\nResults saved to: {args.result_filename}")


if __name__ == "__main__":
    main()

