"""Optional environment-only shared credential for all gateway API routes."""
import hmac

from starlette.responses import JSONResponse
from starlette.datastructures import Headers


class ApiKeyMiddleware:
    def __init__(self, app, *, api_key):
        self.app, self.api_key = app, api_key

    async def __call__(self, scope, receive, send):
        if scope['type'] == 'http' and scope.get('path') != '/health':
            headers = Headers(scope=scope)
            authorization = headers.get('authorization', '')
            bearer = authorization[7:] if authorization.lower().startswith('bearer ') else ''
            supplied = bearer or headers.get('x-api-key', '')
            if not hmac.compare_digest(supplied.encode(), self.api_key.encode()):
                body = {'error': {'type': 'authentication_error', 'message': 'invalid API key'}}
                if scope.get('path', '').startswith('/v1/messages'):
                    body['type'] = 'error'
                await JSONResponse(body, status_code=401)(scope, receive, send)
                return
        await self.app(scope, receive, send)
