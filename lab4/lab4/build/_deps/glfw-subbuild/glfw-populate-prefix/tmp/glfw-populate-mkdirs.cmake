# Distributed under the OSI-approved BSD 3-Clause License.  See accompanying
# file Copyright.txt or https://cmake.org/licensing for details.

cmake_minimum_required(VERSION ${CMAKE_VERSION}) # this file comes with cmake

# If CMAKE_DISABLE_SOURCE_CHANGES is set to true and the source directory is an
# existing directory in our source tree, calling file(MAKE_DIRECTORY) on it
# would cause a fatal error, even though it would be a no-op.
if(NOT EXISTS "C:/Users/Huawei/source/repos/cg-labs-clone/lab4/lab4/build/_deps/glfw-src")
  file(MAKE_DIRECTORY "C:/Users/Huawei/source/repos/cg-labs-clone/lab4/lab4/build/_deps/glfw-src")
endif()
file(MAKE_DIRECTORY
  "C:/Users/Huawei/source/repos/cg-labs-clone/lab4/lab4/build/_deps/glfw-build"
  "C:/Users/Huawei/source/repos/cg-labs-clone/lab4/lab4/build/_deps/glfw-subbuild/glfw-populate-prefix"
  "C:/Users/Huawei/source/repos/cg-labs-clone/lab4/lab4/build/_deps/glfw-subbuild/glfw-populate-prefix/tmp"
  "C:/Users/Huawei/source/repos/cg-labs-clone/lab4/lab4/build/_deps/glfw-subbuild/glfw-populate-prefix/src/glfw-populate-stamp"
  "C:/Users/Huawei/source/repos/cg-labs-clone/lab4/lab4/build/_deps/glfw-subbuild/glfw-populate-prefix/src"
  "C:/Users/Huawei/source/repos/cg-labs-clone/lab4/lab4/build/_deps/glfw-subbuild/glfw-populate-prefix/src/glfw-populate-stamp"
)

set(configSubDirs Debug)
foreach(subDir IN LISTS configSubDirs)
    file(MAKE_DIRECTORY "C:/Users/Huawei/source/repos/cg-labs-clone/lab4/lab4/build/_deps/glfw-subbuild/glfw-populate-prefix/src/glfw-populate-stamp/${subDir}")
endforeach()
if(cfgdir)
  file(MAKE_DIRECTORY "C:/Users/Huawei/source/repos/cg-labs-clone/lab4/lab4/build/_deps/glfw-subbuild/glfw-populate-prefix/src/glfw-populate-stamp${cfgdir}") # cfgdir has leading slash
endif()
