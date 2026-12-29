{%- set api_reference = "/neuralbench/api" if fullname.startswith("neuralbench.") else "../reference" -%}
.. container:: autosummary-back-link

   :doc:`« Back to API reference <{{ api_reference }}>`

{{ fullname | escape | underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}
   :members:
   :exclude-members: model_post_init, model_fields, model_computed_fields, model_config

{% block methods %}{% endblock %}

{% block attributes %}{% endblock %}

.. container:: autosummary-back-link

   :doc:`« Back to API reference <{{ api_reference }}>`
