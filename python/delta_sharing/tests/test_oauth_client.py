#
# Copyright (C) 2021 The Delta Lake Project Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
import os
import tempfile

import jwt
import pytest
import requests
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from datetime import datetime
from requests.models import Response
from unittest.mock import patch

from delta_sharing._internal_auth import ClientSecretOAuthClient, PrivateKeyOAuthClient


class MockServer:
    def __init__(self):
        self.url = "http://localhost:1080/token"
        self.responses = []

    def add_response(self, status_code, json_data):
        response = Response()
        response.status_code = status_code
        response._content = json_data.encode("utf-8")
        self.responses.append(response)

    def get_response(self):
        return self.responses.pop(0)


@pytest.fixture
def mock_server():
    server = MockServer()
    yield server


@pytest.mark.parametrize(
    "response_data, expected_expires_in, expected_access_token",
    [
        # OAuth spec requires 'expires_in' to be an integer, e.g., 3600.
        # See https://datatracker.ietf.org/doc/html/rfc6749#section-5.1
        # But some token endpoints return `expires_in` as a string e.g., "3600".
        # This test ensures the client can handle such cases.
        # The test case ensures that we support both integer and string values
        # for the 'expires_in' field.
        (
            '{"access_token": "test-access-token", "expires_in": 3600, "token_type": "bearer"}',
            3600,
            "test-access-token",
        ),
        (
            '{"access_token": "test-access-token", "expires_in": "3600", "token_type": "bearer"}',
            3600,
            "test-access-token",
        ),
    ],
)
def test_oauth_client_should_parse_token_response_correctly(
    mock_server, response_data, expected_expires_in, expected_access_token
):
    mock_server.add_response(200, response_data)

    with patch("requests.post") as mock_post:
        mock_post.side_effect = lambda *args, **kwargs: mock_server.get_response()
        oauth_client = ClientSecretOAuthClient(
            token_endpoint=mock_server.url,
            client_id="client-id",
            client_secret="client-secret",
        )

        start = datetime.now().timestamp()
        token = oauth_client.client_credentials()
        end = datetime.now().timestamp()

        assert token.access_token == expected_access_token
        assert token.expires_in == expected_expires_in
        assert int(start) <= token.creation_timestamp
        assert token.creation_timestamp <= int(end)


def test_oauth_client_should_handle_401_unauthorized_response(mock_server):
    mock_server.add_response(401, "Unauthorized")

    with patch("requests.post") as mock_post:
        mock_post.side_effect = lambda *args, **kwargs: mock_server.get_response()
        oauth_client = ClientSecretOAuthClient(
            token_endpoint=mock_server.url,
            client_id="client-id",
            client_secret="client-secret",
        )
        try:
            oauth_client.client_credentials()
        except requests.HTTPError as e:
            assert e.response.status_code == 401


@pytest.mark.parametrize(
    "response_data, expected_expires_in, expected_access_token",
    [
        (
            '{"access_token": "pk-test-access-token", "expires_in": 3600, "token_type": "bearer"}',
            3600,
            "pk-test-access-token",
        ),
        (
            (
                '{"access_token": "pk-test-access-token", "expires_in": "3600", '
                '"token_type": "bearer"}'
            ),
            3600,
            "pk-test-access-token",
        ),
    ],
)
def test_private_key_oauth_client_should_parse_token_response_correctly(
    mock_server, response_data, expected_expires_in, expected_access_token
):
    with patch.object(PrivateKeyOAuthClient, "_signed_jwt") as _signed_jwt_mock:
        _signed_jwt_mock.return_value = "mocked _signed_jwt"

        mock_server.add_response(200, response_data)

        with patch("requests.post") as mock_post:
            mock_post.side_effect = lambda *args, **kwargs: mock_server.get_response()
            oauth_client = PrivateKeyOAuthClient(
                token_endpoint=mock_server.url,
                client_id="client-id",
                key_id="key-id",
                private_key="dummy",
                issuer="issuer",
                resource="resource",
                scope="scope",
                algorithm="RS256",
            )
            token = oauth_client.client_credentials()

            assert token.access_token == expected_access_token
            assert token.expires_in == expected_expires_in

        _signed_jwt_mock.assert_called_once()
        header_arg, claims_arg = _signed_jwt_mock.call_args[0]
        assert header_arg["kid"] == "key-id"
        assert header_arg["alg"] == "RS256"
        assert claims_arg["iss"] == "client-id"
        assert claims_arg["resource"] == "resource"
        assert claims_arg["aud"] == "issuer"
        assert claims_arg.get("scope") == "scope"


def test_private_key_oauth_client_should_handle_401_unauthorized_response(mock_server):

    with patch.object(PrivateKeyOAuthClient, "_signed_jwt") as _signed_jwt_mock:
        _signed_jwt_mock.return_value = "mocked _signed_jwt"

        mock_server.add_response(401, "Unauthorized")

        with patch("requests.post") as mock_post:
            mock_post.side_effect = lambda *args, **kwargs: mock_server.get_response()
            oauth_client = PrivateKeyOAuthClient(
                token_endpoint=mock_server.url,
                client_id="client-id",
                key_id="key-id",
                private_key="dummy",
                issuer="issuer",
                scope="scope",
            )
            try:
                oauth_client.client_credentials()
            except requests.HTTPError as e:
                assert e.response.status_code == 401
        _signed_jwt_mock.assert_called_once()


def test_private_key_oauth_client_signed_jwt_produces_valid_token():
    """Test that _signed_jwt produces a valid JWT that can be decoded and verified."""
    # Generate a test RSA key pair
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()

    private_key_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )

    with tempfile.NamedTemporaryFile(mode="wb", suffix=".pem", delete=False) as f:
        f.write(private_key_pem)
        private_key_path = f.name

    try:
        oauth_client = PrivateKeyOAuthClient(
            token_endpoint="http://localhost/token",
            client_id="test-client-id",
            key_id="test-key-id",
            private_key=private_key_path,
            issuer="test-issuer",
            algorithm="RS256",
        )

        jwt_header = {"alg": "RS256", "kid": "test-key-id"}
        jwt_claims = {"iss": "test-client-id", "aud": "test-issuer", "exp": 9999999999}

        signed_token = oauth_client._signed_jwt(jwt_header, jwt_claims)

        # Verify the token can be decoded with the public key
        decoded = jwt.decode(signed_token, public_key, algorithms=["RS256"], audience="test-issuer")

        assert decoded["iss"] == "test-client-id"
        assert decoded["aud"] == "test-issuer"

        # Verify the header contains the kid
        header = jwt.get_unverified_header(signed_token)
        assert header["kid"] == "test-key-id"
        assert header["alg"] == "RS256"
    finally:
        os.unlink(private_key_path)
