import json
import urllib.request


class TfheClient:
    """HTTP client for tfhe-server. Ciphertexts are passed around as base64 strings;
    operands of add/mul/select may also be plain ints in [0, 255]."""

    def __init__(self, server_url="http://localhost:8080"):
        self.server_url = server_url.rstrip("/")

    def _post(self, path, body):
        req = urllib.request.Request(self.server_url + path, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as resp:
            return json.load(resp)

    def health(self):
        with urllib.request.urlopen(self.server_url + "/health") as resp:
            return json.load(resp)["status"] == "ok"

    def encrypt(self, value):
        return self._post("/encrypt", {"value": int(value)})["encrypted_value"]

    def decrypt(self, ct):
        return self._post("/decrypt", {"encrypted_value": ct})["value"]

    def compare(self, ct, threshold):
        """Enc(1) if value > threshold else Enc(0)."""
        # Quantized thresholds may fall outside u8: x <= -1 never holds, x <= 255 always holds
        if threshold < 0:
            return 1
        if threshold >= 255:
            return 0
        return self._post("/compare", {"encrypted_value": ct, "threshold": int(threshold)})["encrypted_result"]

    def select(self, condition, if_true, if_false):
        return self._post("/select", {"condition": condition, "if_true": if_true,
                                      "if_false": if_false})["encrypted_result"]

    def add(self, lhs, rhs):
        return self._post("/add", {"lhs": lhs, "rhs": rhs})["encrypted_result"]

    def mul(self, lhs, rhs):
        return self._post("/mul", {"lhs": lhs, "rhs": rhs})["encrypted_result"]
