#!/usr/bin/env python3
"""
TFHE Server API Client Example

This script demonstrates how to interact with the TFHE Server API
to encrypt values using homomorphic encryption.
"""

import requests
import json
import sys
from typing import Optional

class TFHEClient:
    def __init__(self, server_url: str = "http://localhost:8080"):
        self.server_url = server_url.rstrip('/')
        
    def health_check(self) -> bool:
        """Check if the server is healthy."""
        try:
            response = requests.get(f"{self.server_url}/health", timeout=5)
            return response.status_code == 200
        except requests.exceptions.RequestException as e:
            print(f"Error: Could not connect to server at {self.server_url}")
            print(f"Details: {e}")
            return False
    
    def encrypt(self, value: int) -> Optional[str]:
        """
        Encrypt a u8 value.
        
        Args:
            value: An integer between 0-255
            
        Returns:
            Base64-encoded encrypted value, or None if encryption fails
        """
        if not 0 <= value <= 255:
            raise ValueError(f"Value must be between 0 and 255, got {value}")
        
        try:
            response = requests.post(
                f"{self.server_url}/encrypt",
                json={"value": value},
                timeout=10
            )
            response.raise_for_status()
            data = response.json()
            return data.get("encrypted_value")
        except requests.exceptions.RequestException as e:
            print(f"Error encrypting value: {e}")
            return None
    
    def encrypt_batch(self, values: list[int]) -> dict:
        """
        Encrypt multiple values.
        
        Args:
            values: List of integers between 0-255
            
        Returns:
            Dictionary mapping original values to encrypted values
        """
        results = {}
        for value in values:
            encrypted = self.encrypt(value)
            if encrypted:
                results[value] = encrypted
        return results
    
    def compare(self, encrypted_value: str, threshold: int) -> Optional[str]:
        """
        Compare an encrypted value with a threshold.
        
        Args:
            encrypted_value: Base64-encoded encrypted value
            threshold: Plain u8 threshold value (0-255)
            
        Returns:
            Base64-encoded encrypted result (1 if value > threshold, 0 otherwise)
        """
        if not 0 <= threshold <= 255:
            raise ValueError(f"Threshold must be between 0 and 255, got {threshold}")
        
        try:
            response = requests.post(
                f"{self.server_url}/compare",
                json={"encrypted_value": encrypted_value, "threshold": threshold},
                timeout=10
            )
            response.raise_for_status()
            data = response.json()
            return data.get("encrypted_result")
        except requests.exceptions.RequestException as e:
            print(f"Error comparing values: {e}")
            return None


def main():
    """Example usage of the TFHE Client."""
    
    # Initialize client
    server_url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080"
    client = TFHEClient(server_url)
    
    print(f"TFHE Server Client - Connecting to {server_url}")
    print("=" * 50)
    print()
    
    # Check health
    print("1. Checking server health...")
    if client.health_check():
        print("   ✓ Server is healthy!")
    else:
        print("   ✗ Server is not responding")
        sys.exit(1)
    print()
    
    # Encrypt single value
    print("2. Encrypting value 42...")
    encrypted = client.encrypt(42)
    if encrypted:
        print(f"   ✓ Encrypted: {encrypted[:50]}...")
    else:
        print("   ✗ Encryption failed")
        sys.exit(1)
    print()
    
    # Encrypt batch
    print("3. Encrypting batch [10, 100, 255]...")
    batch_results = client.encrypt_batch([10, 100, 255])
    for original, encrypted_val in batch_results.items():
        print(f"   {original:3d} -> {encrypted_val[:40]}...")
    print()
    
    # Interactive mode
    print("4. Interactive encryption:")
    while True:
        try:
            user_input = input("   Enter a value (0-255) or 'quit' to exit: ").strip()
            if user_input.lower() == 'quit':
                break
            
            value = int(user_input)
            encrypted = client.encrypt(value)
            if encrypted:
                print(f"   Encrypted: {encrypted[:50]}...")
            else:
                print("   Encryption failed, try again")
        except ValueError:
            print(f"   Invalid input, please enter a number between 0-255")
        except KeyboardInterrupt:
            break
    
    # Compare example
    print()
    print("5. Testing comparison (encrypted value > threshold):")
    if batch_results:
        # Use the first encrypted value from batch
        first_encrypted = list(batch_results.values())[0]
        first_value = list(batch_results.keys())[0]
        threshold = max(0, first_value - 1)  # Threshold lower than value
        
        print(f"   Encrypted value: {first_value}")
        print(f"   Threshold: {threshold}")
        result = client.compare(first_encrypted, threshold)
        if result:
            print(f"   Result (encrypted 1 means value > threshold): {result[:50]}...")
        else:
            print("   Comparison failed")
    
    print()
    print("✓ Done!")


if __name__ == "__main__":
    main()
