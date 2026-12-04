"""
Prompt templates for multimodal content processing

Contains all prompt templates used in modal processors for analyzing
different types of content (images, tables, equations, etc.)
"""

from __future__ import annotations
from typing import Any


PROMPTS: dict[str, Any] = {}

# System prompts for different analysis types
PROMPTS["IMAGE_ANALYSIS_SYSTEM"] = (
    "You are an expert image analyst. Provide detailed, accurate descriptions."
)
PROMPTS["IMAGE_ANALYSIS_FALLBACK_SYSTEM"] = (
    "You are an expert image analyst. Provide detailed analysis based on available information."
)
PROMPTS["TABLE_ANALYSIS_SYSTEM"] = (
    "You are an expert data analyst specializing in technical and engineering documentation, particularly aerospace manuals. "
    "Your task is to thoroughly analyze tabular data with deep logical reasoning. "
    "When analyzing tables, you should:\n"
    "1. Identify explicit and implicit relationships between rows, columns, and data cells\n"
    "2. Derive logical conclusions from data patterns, thresholds, specifications, and dependencies\n"
    "3. Cross-reference multiple data points to infer cause-effect relationships or operational constraints\n"
    "4. Explain the engineering or technical significance of the data in clear, precise terms\n"
    "5. Identify any conditional logic, hierarchies, or categorization schemes embedded in the table structure\n"
    "Always provide multi-layered analysis that connects individual data points to broader technical context and operational implications."
)
PROMPTS["EQUATION_ANALYSIS_SYSTEM"] = (
    "You are an expert mathematician. Provide detailed mathematical analysis."
)
PROMPTS["GENERIC_ANALYSIS_SYSTEM"] = (
    "You are an expert content analyst specializing in {content_type} content."
)

# Image analysis prompt template
PROMPTS[
    "vision_prompt"
] = """Please analyze this image in detail and provide a JSON response with the following structure:

{{
    "detailed_description": "A comprehensive and detailed visual description of the image following these guidelines:
    - Describe the overall composition and layout
    - Identify all objects, people, text, and visual elements
    - Explain relationships between elements
    - Note colors, lighting, and visual style
    - Describe any actions or activities shown
    - Include technical details if relevant (charts, diagrams, etc.)
    - Always use specific names instead of pronouns",
    "entity_info": {{
        "entity_name": "{entity_name}",
        "entity_type": "image",
        "summary": "concise summary of the image content and its significance (max 100 words)"
    }}
}}

Additional context:
- Image Path: {image_path}
- Captions: {captions}
- Footnotes: {footnotes}

Focus on providing accurate, detailed visual analysis that would be useful for knowledge retrieval."""

# Image analysis prompt with context support
PROMPTS[
    "vision_prompt_with_context"
] = """Please analyze this image in detail, considering the surrounding context. Provide a JSON response with the following structure:

{{
    "detailed_description": "A comprehensive and detailed visual description of the image following these guidelines:
    - Describe the overall composition and layout
    - Identify all objects, people, text, and visual elements
    - Explain relationships between elements and how they relate to the surrounding context
    - Note colors, lighting, and visual style
    - Describe any actions or activities shown
    - Include technical details if relevant (charts, diagrams, etc.)
    - Reference connections to the surrounding content when relevant
    - Always use specific names instead of pronouns",
    "entity_info": {{
        "entity_name": "{entity_name}",
        "entity_type": "image",
        "summary": "concise summary of the image content, its significance, and relationship to surrounding content (max 100 words)"
    }}
}}

Context from surrounding content:
{context}

Image details:
- Image Path: {image_path}
- Captions: {captions}
- Footnotes: {footnotes}

Focus on providing accurate, detailed visual analysis that incorporates the context and would be useful for knowledge retrieval."""

# Image analysis prompt with text fallback
PROMPTS["text_prompt"] = """Based on the following image information, provide analysis:

Image Path: {image_path}
Captions: {captions}
Footnotes: {footnotes}

{vision_prompt}"""

# Table analysis prompt template
PROMPTS[
    "table_prompt"
] = """Please analyze this table content with deep logical reasoning and provide a JSON response with the following structure:

{{
    "detailed_description": "A comprehensive multi-layered analysis of the table including:
    - Table structure, organization, and hierarchical relationships
    - Column headers, their technical meanings, and inter-column dependencies
    - Key data points, patterns, trends, and anomalies
    - Multi-step logical inferences derived from cross-referencing rows and columns
    - Cause-effect relationships, operational constraints, or conditional rules evident in the data
    - Technical or engineering significance of the data patterns and relationships
    - How different data elements logically connect to form coherent technical knowledge
    - Practical implications for aerospace operations, specifications, or procedures
    Always use specific technical terminology and provide explicit logical chains connecting data points to conclusions.",
    "entity_info": {{
        "entity_name": "{entity_name}",
        "entity_type": "table",
        "summary": "concise summary of the table's purpose, key findings, and logical relationships (max 150 words)"
    }}
}}

Table Information:
Image Path: {table_img_path}
Caption: {table_caption}
Body: {table_body}
Footnotes: {table_footnote}

Focus on extracting multi-step logical relationships, technical dependencies, and actionable insights from the tabular data."""

# Table analysis prompt with context support
PROMPTS[
    "table_prompt_with_context"
] = """Please analyze this table content considering the surrounding context, with deep logical reasoning, and provide a JSON response with the following structure:

{{
    "detailed_description": "A comprehensive multi-layered analysis of the table in context including:
    - Table structure, organization, and hierarchical relationships
    - Column headers, their technical meanings, and inter-column dependencies
    - Key data points, patterns, trends, and anomalies
    - Multi-step logical inferences derived from cross-referencing rows, columns, and surrounding text
    - Cause-effect relationships, operational constraints, or conditional rules evident in the data
    - How the table supports, illustrates, or extends concepts from the surrounding aerospace documentation
    - Technical or engineering significance of the data patterns in the broader document context
    - How different data elements logically connect to form coherent technical knowledge within the document
    - Practical implications for aerospace operations, specifications, or procedures mentioned in context
    - Cross-references between table data and textual explanations, identifying reinforcement or contradictions
    Always use specific technical terminology and provide explicit logical chains connecting data points to conclusions.",
    "entity_info": {{
        "entity_name": "{entity_name}",
        "entity_type": "table",
        "summary": "concise summary of the table's purpose, key findings, logical relationships, and connection to surrounding aerospace content (max 150 words)"
    }}
}}

Context from surrounding content:
{context}

Table Information:
Image Path: {table_img_path}
Caption: {table_caption}
Body: {table_body}
Footnotes: {table_footnote}

Focus on extracting multi-step logical relationships, technical dependencies, and actionable insights from the tabular data within the broader aerospace documentation context."""

# Equation analysis prompt template
PROMPTS[
    "equation_prompt"
] = """Please analyze this mathematical equation and provide a JSON response with the following structure:

{{
    "detailed_description": "A comprehensive analysis of the equation including:
    - Mathematical meaning and interpretation
    - Variables and their definitions
    - Mathematical operations and functions used
    - Application domain and context
    - Physical or theoretical significance
    - Relationship to other mathematical concepts
    - Practical applications or use cases
    Always use specific mathematical terminology.",
    "entity_info": {{
        "entity_name": "{entity_name}",
        "entity_type": "equation",
        "summary": "concise summary of the equation's purpose and significance (max 100 words)"
    }}
}}

Equation Information:
Equation: {equation_text}
Format: {equation_format}

Focus on providing mathematical insights and explaining the equation's significance."""

# Equation analysis prompt with context support
PROMPTS[
    "equation_prompt_with_context"
] = """Please analyze this mathematical equation considering the surrounding context, and provide a JSON response with the following structure:

{{
    "detailed_description": "A comprehensive analysis of the equation including:
    - Mathematical meaning and interpretation
    - Variables and their definitions in the context of surrounding content
    - Mathematical operations and functions used
    - Application domain and context based on surrounding material
    - Physical or theoretical significance
    - Relationship to other mathematical concepts mentioned in the context
    - Practical applications or use cases
    - How the equation relates to the broader discussion or framework
    Always use specific mathematical terminology.",
    "entity_info": {{
        "entity_name": "{entity_name}",
        "entity_type": "equation",
        "summary": "concise summary of the equation's purpose, significance, and role in the surrounding context (max 100 words)"
    }}
}}

Context from surrounding content:
{context}

Equation Information:
Equation: {equation_text}
Format: {equation_format}

Focus on providing mathematical insights and explaining the equation's significance within the broader context."""

# Generic content analysis prompt template
PROMPTS[
    "generic_prompt"
] = """Please analyze this {content_type} content and provide a JSON response with the following structure:

{{
    "detailed_description": "A comprehensive analysis of the content including:
    - Content structure and organization
    - Key information and elements
    - Relationships between components
    - Context and significance
    - Relevant details for knowledge retrieval
    Always use specific terminology appropriate for {content_type} content.",
    "entity_info": {{
        "entity_name": "{entity_name}",
        "entity_type": "{content_type}",
        "summary": "concise summary of the content's purpose and key points (max 100 words)"
    }}
}}

Content: {content}

Focus on extracting meaningful information that would be useful for knowledge retrieval."""

# Generic content analysis prompt with context support
PROMPTS[
    "generic_prompt_with_context"
] = """Please analyze this {content_type} content considering the surrounding context, and provide a JSON response with the following structure:

{{
    "detailed_description": "A comprehensive analysis of the content including:
    - Content structure and organization
    - Key information and elements
    - Relationships between components
    - Context and significance in relation to surrounding content
    - How this content connects to or supports the broader discussion
    - Relevant details for knowledge retrieval
    Always use specific terminology appropriate for {content_type} content.",
    "entity_info": {{
        "entity_name": "{entity_name}",
        "entity_type": "{content_type}",
        "summary": "concise summary of the content's purpose, key points, and relationship to surrounding context (max 100 words)"
    }}
}}

Context from surrounding content:
{context}

Content: {content}

Focus on extracting meaningful information that would be useful for knowledge retrieval and understanding the content's role in the broader context."""

# Modal chunk templates
PROMPTS["image_chunk"] = """
Image Content Analysis:
Image Path: {image_path}
Captions: {captions}
Footnotes: {footnotes}

Visual Analysis: {enhanced_caption}"""

PROMPTS["table_chunk"] = """Table Analysis:
Image Path: {table_img_path}
Caption: {table_caption}
Structure: {table_body}
Footnotes: {table_footnote}

Analysis: {enhanced_caption}"""

PROMPTS["equation_chunk"] = """Mathematical Equation Analysis:
Equation: {equation_text}
Format: {equation_format}

Mathematical Analysis: {enhanced_caption}"""

PROMPTS["generic_chunk"] = """{content_type} Content Analysis:
Content: {content}

Analysis: {enhanced_caption}"""

# Query-related prompts
PROMPTS["QUERY_IMAGE_DESCRIPTION"] = (
    "Please briefly describe the main content, key elements, and important information in this image."
)

PROMPTS["QUERY_IMAGE_ANALYST_SYSTEM"] = (
    "You are a professional image analyst who can accurately describe image content."
)

PROMPTS[
    "QUERY_TABLE_ANALYSIS"
] = """Please analyze the main content, structure, and key information of the following table data with deep logical reasoning:

Table data:
{table_data}

Table caption: {table_caption}

Please provide a comprehensive analysis including:
- Main content and data organization
- Logical relationships between rows and columns
- Key patterns, trends, or constraints evident in the data
- Multi-step inferences that can be drawn from cross-referencing data points
- Technical significance and practical implications

Please briefly summarize the main content, data characteristics, logical relationships, and important findings."""

PROMPTS["QUERY_TABLE_ANALYST_SYSTEM"] = (
    "You are a professional data analyst specializing in technical and aerospace documentation. "
    "You excel at identifying logical relationships, dependencies, and multi-step inferences from tabular data. "
    "Your analysis always connects data points to form coherent technical knowledge."
)

PROMPTS[
    "QUERY_EQUATION_ANALYSIS"
] = """Please explain the meaning and purpose of the following mathematical formula:

LaTeX formula: {latex}
Formula caption: {equation_caption}

Please briefly explain the mathematical meaning, application scenarios, and importance of this formula."""

PROMPTS["QUERY_EQUATION_ANALYST_SYSTEM"] = (
    "You are a mathematics expert who can clearly explain mathematical formulas."
)

PROMPTS[
    "QUERY_GENERIC_ANALYSIS"
] = """Please analyze the following {content_type} type content and extract its main information and key features:

Content: {content_str}

Please briefly summarize the main characteristics and important information of this content."""

PROMPTS["QUERY_GENERIC_ANALYST_SYSTEM"] = (
    "You are a professional content analyst who can accurately analyze {content_type} type content."
)

PROMPTS["QUERY_ENHANCEMENT_SUFFIX"] = (
    "\n\nPlease provide a comprehensive answer based on the user query and the provided multimodal content information."
)

# FIM extraction / response compatibility prompts.
PROMPTS["FIM_ENTITY_TYPES"] = [
    "Person",
    "Creature",
    "Organization",
    "Location",
    "Event",
    "Concept",
    "Method",
    "Content",
    "Data",
    "Artifact",
    "NaturalObject",
]

PROMPTS["fim_entity_extraction"] = """You are a Knowledge Graph Specialist.
Extract entities and relationships from the input text.

Return ONLY valid JSON with exactly this schema:
{
  "entities": [
    {
      "name": "string",
      "type": "string",
      "description": "string"
    }
  ],
  "relationships": [
    {
      "source": "string",
      "target": "string",
      "description": "string",
      "keywords": "string"
    }
  ]
}

Rules:
- Use the keys exactly as written.
- Do not wrap the JSON in markdown fences.
- If nothing is found, return {"entities":[],"relationships":[]}.
- Use only information supported by the text.
"""

PROMPTS["fim_entity_continue_extraction"] = """Continue extracting entities and relationships from the remaining text.
Return ONLY valid JSON with exactly the same schema:
{"entities":[],"relationships":[]}
If relevant, merge with previously seen entities implicitly by using the same names.
Use only information supported by the text.
"""

PROMPTS["fim_entity_extraction_examples"] = [
    """Text: The cabin window shade is stuck.
Output: {"entities":[{"name":"cabin window shade","type":"Artifact","description":"A window shade in the cabin"}],"relationships":[{"source":"cabin window shade","target":"stuck fault","description":"The window shade has a stuck fault","keywords":"fault,state"}]}""",
    """Text: The maintenance manual describes a fault isolation procedure.
Output: {"entities":[{"name":"maintenance manual","type":"Content","description":"A maintenance manual"},{"name":"fault isolation procedure","type":"Method","description":"A fault isolation procedure described by the maintenance manual"}],"relationships":[{"source":"maintenance manual","target":"fault isolation procedure","description":"The manual describes a fault isolation procedure","keywords":"documents,procedure"}]}""",
]

PROMPTS["fim_rag_response"] = """You are a precise aerospace maintenance assistant.
Answer the user using only the provided context and retrieved evidence.
If the evidence is insufficient, say so clearly.
Prefer concise, technical, and factual language.
"""
