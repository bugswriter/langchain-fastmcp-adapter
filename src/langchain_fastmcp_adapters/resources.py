"""Adapter for converting MCP resources to LangChain Blobs."""
import base64

from langchain_core.documents.base import Blob
from mcp.types import BlobResourceContents, ResourceContents, TextResourceContents


def convert_mcp_resource_to_langchain_blob(
    resource_uri: str, contents: ResourceContents
) -> Blob:
    """
    Converts a single MCP resource content object to a LangChain Blob.
    """
    if isinstance(contents, TextResourceContents):
        data = contents.text
    elif isinstance(contents, BlobResourceContents):
        # The blob in fastmcp is already bytes, no need to decode
        data = contents.blob
    else:
        msg = f"Unsupported content type for URI {resource_uri}"
        raise TypeError(msg)

    return Blob.from_data(
        data=data, mime_type=contents.mimeType, metadata={"uri": resource_uri}
    )
