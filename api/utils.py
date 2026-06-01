"""
API Utilities
"""

import logging

logger = logging.getLogger(__name__)


def format_response(success, data=None, message=None, error=None):
    """
    Format standard API response
    
    Args:
        success: Boolean indicating success
        data: Response data
        message: Optional message
        error: Optional error message
        
    Returns:
        Dictionary formatted as JSON response
    """
    response = {
        'success': success,
        'data': data,
        'message': message,
        'error': error
    }
    
    # Remove None values
    response = {k: v for k, v in response.items() if v is not None}
    
    return response
