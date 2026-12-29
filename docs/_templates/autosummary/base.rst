{%- set api_reference = "/neuralbench/api" if fullname.startswith("neuralbench.") else "../reference" -%}
.. container:: autosummary-back-link

   :doc:`← Back to API reference <{{ api_reference }}>`

{{ fullname | escape | underline }}

.. currentmodule:: {{ module }}

.. auto{{ objtype }}:: {{ objname }}

.. container:: autosummary-back-link

   :doc:`← Back to API reference <{{ api_reference }}>`
