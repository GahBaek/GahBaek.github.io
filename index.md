---
title: Home
permalink: /
---

{% assign latest_briefing = site.briefings | sort: "date" | last %}
{% if latest_briefing and latest_briefing.news and latest_briefing.news != "" %}
<section class="section">
  <div class="section-head">
    <h2>Security news · {{ latest_briefing.date | date: "%m.%d" }}</h2>
    <a href="{{ '/briefing/' | relative_url }}">Full briefing →</a>
  </div>
  <div class="article-body news-digest">
{{ latest_briefing.news | markdownify }}
  </div>
</section>
{% elsif site.posts.size > 0 %}
<section class="section">
  <div class="section-head">
    <h2>Recent posts</h2>
    <a href="{{ '/blog/' | relative_url }}">All posts →</a>
  </div>
  <ul class="entry-list">
  {% for post in site.posts limit: 5 %}
    <li><a href="{{ post.url | relative_url }}">
      <time datetime="{{ post.date | date_to_xmlschema }}">{{ post.date | date: "%Y.%m.%d" }}</time>
      <span class="title">{{ post.title }}</span>
      <span class="tag">{{ post.categories | first }}</span>
    </a></li>
  {% endfor %}
  </ul>
</section>
{% endif %}

{% assign reviews = site.paper_reviews | sort: "date" | reverse %}
<section class="section">
  <div class="section-head">
    <h2>Paper reviews</h2>
    <a href="{{ '/paper-reviews/' | relative_url }}">All reviews →</a>
  </div>
  <ul class="entry-list stacked">
  {% for review in reviews limit: 3 %}
    <li><a href="{{ review.url | relative_url }}">
      <span class="title">{{ review.title }}</span>
      <span class="entry-meta">
        <time datetime="{{ review.date | date_to_xmlschema }}">{{ review.date | date: "%Y.%m.%d" }}</time>
        {% if review.pdf %}<span>Slides</span>{% endif %}
      </span>
    </a></li>
  {% endfor %}
  </ul>
</section>
