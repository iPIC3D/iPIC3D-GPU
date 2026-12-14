/* iPIC3D was originally developed by Stefano Markidis and Giovanni Lapenta.
 * This release was contributed by Alec Johnson and Ivy Bo Peng.
 * Publications that use results from iPIC3D need to properly cite
 * 'S. Markidis, G. Lapenta, and Rizwan-uddin. "Multi-scale simulations of
 * plasma with iPIC3D." Mathematics and Computers in Simulation 80.7 (2010):
 * 1509-1519.'
 *
 *        Copyright 2015 KTH Royal Institute of Technology
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *         http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// ConfigFile.h
// Class for reading named values from configuration files
// Richard J. Wagner v2.1 24 May 2004 wagnerr@umich.edu

// Copyright (c) 2004 Richard J. Wagner
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to
// deal in the Software without restriction, including without limitation the
// rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
// sell copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
// FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
// IN THE SOFTWARE.

// Typical usage
// -------------
//
// Given a configuration file "settings.inp":
// atoms = 25
// length = 8.0 # nanometers
// name = Reece Surcher
//
// Named values are read in various ways, with or without default values:
// ConfigFile config( "settings.inp" );
// int atoms = config.read<int>( "atoms" );
// double length = config.read( "length", 10.0 );
// string author, title;
// config.readInto( author, "name" );
// config.readInto( title, "title", string("Untitled") );
//
// See file example.cpp for more examples.

#ifndef SRC_INCLUDE_CONFIG_FILE_H
#define SRC_INCLUDE_CONFIG_FILE_H

#include "parseNumber.h"
#include <fstream>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

using std::string;

class ConfigFile {
  // Data
protected:
  string myDelimiter;                  // separator between key and value
  string myComment;                    // separator between value and comments
  string mySentry;                     // optional string to signal end of file
  std::map<string, string> myContents; // extracted keys and values

  // Methods
public:
  ConfigFile(string filename, string delimiter = "=", string comment = "#",
             string sentry = "EndConfigFile");
  ConfigFile();

  // Search for key and read value or optional default value
  template <class T> T read(const string& key) const; // call as read<T>
  template <class T> T read(const string& key, const T& value) const;
  template <class T> bool readInto(T& var, const string& key) const;
  template <class T>
  bool readInto(T& var, const string& key, const T& value) const;

  struct InputError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
  };

  enum class BoolFormat { Flag, Binary, YesNo };
  static bool parseBool(const string& key, const string& text,
                        BoolFormat format);
  // An absent switch keeps the caller's typed default.
  void readSwitch(const string& key, bool& value,
                  BoolFormat format = BoolFormat::Binary) const;

  // Includes lists from probe trajectory files. Callers check cardinality.
  template <class T>
  static bool readList(std::string_view text, std::vector<T>& values);

  // Modify keys and values
  template <class T> void add(string key, const T& value);
  void remove(const string& key);

  // Check whether key exists in configuration
  bool keyExists(const string& key) const;

  // Check or change configuration syntax
  string getDelimiter() const { return myDelimiter; }
  string getComment() const { return myComment; }
  string getSentry() const { return mySentry; }
  string setDelimiter(const string& s) {
    string old = myDelimiter;
    myDelimiter = s;
    return old;
  }
  string setComment(const string& s) {
    string old = myComment;
    myComment = s;
    return old;
  }

  // Write or read configuration
  friend std::ostream& operator<<(std::ostream& os, const ConfigFile& cf);
  friend std::istream& operator>>(std::istream& is, ConfigFile& cf);

protected:
  static constexpr char whitespace[] = " \n\t\v\r\f";
  const string* findValue(const string& key) const {
    const auto p = myContents.find(key);
    return p == myContents.end() ? nullptr : &p->second;
  }
  template <class T> static string T_as_string(const T& t);
  template <class T> static T convert(const string& key, const string& text);
  template <class T> static bool readNumber(std::string_view token, T& value);
  static void trim(string& s);

  // Exception types
public:
  struct file_not_found {
    string filename;
    file_not_found(const string& filename_ = string()) : filename(filename_) {}
  };
  struct key_not_found {
    string key;
    key_not_found(const string& key_ = string()) : key(key_) {}
  };
};

/* static */
template <class T> string ConfigFile::T_as_string(const T& t) {
  // Match the deck syntax and preserve the value on a numeric round trip.
  std::ostringstream ost;
  ost.imbue(std::locale::classic());
  if constexpr (std::is_floating_point_v<T>)
    ost.precision(std::numeric_limits<T>::max_digits10);
  ost << t;
  return ost.str();
}

// Decks allow a leading plus. from_chars accepts only a leading minus.
template <class T>
bool ConfigFile::readNumber(std::string_view token, T& value) {
  if (token.size() > 1 && token.front() == '+' && token[1] != '-')
    token.remove_prefix(1);
  return iPic3D::parseNumber(token, value);
}

template <class T>
bool ConfigFile::readList(std::string_view text, std::vector<T>& values) {
  values.clear();
  auto first = text.find_first_not_of(whitespace);
  while (first != text.npos) {
    const auto end = text.find_first_of(whitespace, first);
    T value;
    if (!readNumber(text.substr(first, end - first), value))
      return false;
    values.push_back(value);
    first = text.find_first_not_of(whitespace, end);
  }
  return true;
}

template <class T>
T ConfigFile::convert(const string& key, const string& text) {
  if constexpr (std::is_same_v<T, string>) {
    return text;
  } else if constexpr (std::is_same_v<T, bool>) {
    return parseBool(key, text, BoolFormat::Flag);
  } else {
    T value{};
    if (!readNumber(text, value)) {
      const char* expected =
          std::is_integral_v<T> ? "one integer" : "one finite number";
      throw InputError(key + " needs " + expected + ", got '" + text + "'");
    }
    return value;
  }
}

template <class T> T ConfigFile::read(const string& key) const {
  const auto* text = findValue(key);
  if (!text)
    throw InputError("key not found: " + key);
  return convert<T>(key, *text);
}

template <class T> T ConfigFile::read(const string& key, const T& value) const {
  const auto* text = findValue(key);
  return text ? convert<T>(key, *text) : value;
}

template <class T> bool ConfigFile::readInto(T& var, const string& key) const {
  const auto* text = findValue(key);
  if (!text)
    return false;
  var = convert<T>(key, *text);
  return true;
}

template <class T>
bool ConfigFile::readInto(T& var, const string& key, const T& value) const {
  if (readInto(var, key))
    return true;
  var = value;
  return false;
}

template <class T> void ConfigFile::add(string key, const T& value) {
  // Add a key with given value
  string v = T_as_string(value);
  trim(key);
  trim(v);
  myContents[key] = v;
  return;
}

// Release notes:
// v1.0 21 May 1999
// + First release
// + Template read() access only through non-member readConfigFile()
// + ConfigurationFileBool is only built-in helper class
//
// v2.0 3 May 2002
// + Shortened name from ConfigurationFile to ConfigFile
// + Implemented template member functions
// + Changed default comment separator from % to #
// + Enabled reading of multiple-line values
//
// v2.1 24 May 2004
// + Made template specializations inline to avoid compiler-dependent linkage
// + Allowed comments within multiple-line values
// + Enabled blank line termination for multiple-line values
// + Added optional sentry to detect end of configuration file
// + Rewrote messy trimWhitespace() function as elegant trim()

#endif // SRC_INCLUDE_CONFIG_FILE_H
